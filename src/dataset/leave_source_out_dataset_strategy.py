"""Leave-one-source-out dataset strategy.

Holds out one data source at a time as the test set and trains on every other
source. This is the split that answers whether the model transfers to a lab,
protocol and readout it has never seen, which the within-source splits cannot
measure: pooled organoid tables mix screens that differ in exposure time, assay
chemistry, curve-fitting method and response normalisation, so a model can score
well by learning each source's offset rather than the biology.

Validation is drawn from the training sources by donor, reusing the grouping of
:class:`PatientGroupedDatasetStrategy`, so a sibling organoid never bridges the
train/validation boundary either.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator, Optional, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.dataset.patient_grouped_dataset_strategy import (
    MIN_TRAIN_VAL_PATIENTS,
    PatientGroupedDatasetStrategy,
)

SOURCE_COLUMN = "source"
MIN_UNIQUE_SOURCES = 2
MIN_TEST_PAIRS = 20


class LeaveSourceOutDatasetStrategy(PatientGroupedDatasetStrategy):
    """Dataset strategy whose every fold tests on one entirely unseen source."""

    @staticmethod
    def resolve_source_column(dataset_df: pd.DataFrame) -> str:
        """Return the source column, refusing to guess when it is absent."""
        if SOURCE_COLUMN not in dataset_df.columns:
            raise ValueError(
                f"The response table has no '{SOURCE_COLUMN}' column, so there is nothing "
                "to leave out. Stamp each row with the screen it came from in the dataset "
                "creator before selecting the leave_source_out split."
            )
        missing = dataset_df[SOURCE_COLUMN].isna().sum()
        if missing:
            raise ValueError(
                f"{missing} row(s) have no {SOURCE_COLUMN}. A blank source would become a "
                "fold of its own and defeat the point of the split."
            )
        return SOURCE_COLUMN

    def _source_series(self, dataset_df: pd.DataFrame) -> pd.Series:
        return dataset_df[self.resolve_source_column(dataset_df)].astype(str)

    def _ordered_sources(self, sources: pd.Series) -> Sequence[str]:
        """Return the sources in a fixed order so fold numbers mean the same thing twice."""
        return sorted(sources.unique())

    def _warn_on_shared_donors(self, dataset_df: pd.DataFrame, sources: pd.Series) -> None:
        """Flag donors that appear under more than one source.

        Holding a source out separates labs, not necessarily people: a patient whose
        organoid was screened twice would still bridge the split.
        """
        group_column = self.resolve_group_column(dataset_df)
        if group_column != "patient_id":
            return
        donors = dataset_df[group_column].astype(str)
        per_donor = sources.groupby(donors).nunique()
        shared = per_donor[per_donor > 1]
        if len(shared):
            logging.warning(
                "%d donor(s) appear under more than one source (%s). Holding a source out "
                "does not separate them; drop or merge these rows if the comparison is "
                "meant to be between unrelated patients.",
                len(shared),
                ", ".join(map(str, shared.index[:10])),
            )

    @staticmethod
    def _log_source_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """Report how much of the held-out source the training sources actually cover."""
        train_drugs = set(train_df["drug_name"].astype(str))
        test_drugs = set(test_df["drug_name"].astype(str))
        shared = train_drugs & test_drugs
        logging.info(
            "Held-out source coverage - drugs seen in training: %d/%d (%.0f%%), "
            "drugs never seen: %d",
            len(shared),
            len(test_drugs),
            100.0 * len(shared) / max(1, len(test_drugs)),
            len(test_drugs - train_drugs),
        )

    def _resolve_held_out_source(self, ordered_sources: Sequence[str]) -> str:
        """Return the single source to hold out, which the caller must name."""
        requested = getattr(self, "held_out_source", None)
        if not requested:
            raise ValueError(
                "A single leave_source_out split needs --held_out_source, because which "
                "source is held out decides what the run measures. Available sources: "
                + ", ".join(ordered_sources)
                + ". Use --n_splits greater than 1 to rotate over every source instead."
            )
        if str(requested) not in ordered_sources:
            raise ValueError(
                f"--held_out_source {requested!r} is not in the response table. "
                "Available sources: " + ", ".join(ordered_sources)
            )
        return str(requested)

    def _split_training_sources(
        self,
        dataset_df: pd.DataFrame,
        train_val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        random_state: Optional[int],
        relative_val_size: float,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Carve a donor-grouped validation set out of the training sources."""
        donors = self._group_series(train_val_df)
        unique_donors = donors.unique()
        if len(unique_donors) < MIN_TRAIN_VAL_PATIENTS:
            raise ValueError(
                f"The training sources hold only {len(unique_donors)} donor(s), too few to "
                "keep a validation set separate from the training set."
            )
        train_donors, val_donors = train_test_split(
            unique_donors,
            test_size=relative_val_size,
            random_state=random_state,
        )
        train_df = train_val_df[donors.isin(train_donors)]
        val_df = train_val_df[donors.isin(val_donors)]
        return train_df, val_df, test_df

    def split_dataset(
        self,
        dataset_df: pd.DataFrame,
        random_state: Optional[int],
    ) -> Tuple[pd.DataFrame, ...]:
        """Split with one named source as the test set."""
        if self.training_mode == "full":
            return self._full_training_split(dataset_df)

        sources = self._source_series(dataset_df)
        ordered_sources = self._ordered_sources(sources)
        if len(ordered_sources) < MIN_UNIQUE_SOURCES:
            raise ValueError(
                f"leave_source_out needs at least {MIN_UNIQUE_SOURCES} sources "
                f"(found {len(ordered_sources)}: {', '.join(ordered_sources)})."
            )
        self._warn_on_shared_donors(dataset_df, sources)

        if not self.has_test_split:
            raise ValueError(
                "leave_source_out exists to evaluate a held-out source, so it cannot run "
                "without a test split."
            )

        held_out = self._resolve_held_out_source(ordered_sources)
        test_df = dataset_df[sources == held_out]
        train_val_df = dataset_df[sources != held_out]
        relative_val_size = self._relative_val_size_for_kfold(len(ordered_sources))

        frames = self._split_training_sources(
            dataset_df, train_val_df, test_df, random_state, relative_val_size
        )
        x_train, x_val, x_test, y_train, y_val, y_test = self._build_xy_triplet(*frames)
        self._log_group_counts(f"Leave-source-out [{held_out}]", dataset_df, sources, frames)
        self._log_source_overlap(frames[0], frames[2])
        self._validate_r2_prerequisites(y_train, y_val, y_test)
        return x_train, x_val, x_test, y_train, y_val, y_test

    def _iter_folds(
        self,
        dataset_df: pd.DataFrame,
        random_state: Optional[int],
    ) -> Iterator[Tuple[Any, ...]]:
        """Yield one fold per source, each testing on that source alone."""
        sources = self._source_series(dataset_df)
        ordered_sources = self._ordered_sources(sources)
        if len(ordered_sources) < MIN_UNIQUE_SOURCES:
            raise ValueError(
                f"leave_source_out needs at least {MIN_UNIQUE_SOURCES} sources "
                f"(found {len(ordered_sources)}: {', '.join(ordered_sources)})."
            )
        self._warn_on_shared_donors(dataset_df, sources)

        requested = max(1, int(self.n_splits))
        n_folds = len(ordered_sources)
        if requested == 1:
            yield (1, 1) + tuple(self.split_dataset(dataset_df, random_state))
            return
        if requested != n_folds:
            # The number of folds is a property of the data, not a free parameter.
            logging.warning(
                "--n_splits %d is ignored: leave_source_out runs one fold per source, "
                "so this dataset gives %d folds (%s).",
                requested,
                n_folds,
                ", ".join(ordered_sources),
            )

        relative_val_size = self._relative_val_size_for_kfold(n_folds)
        logging.info(
            "Leave-source-out enabled: %d folds over sources %s.",
            n_folds,
            ", ".join(ordered_sources),
        )

        for fold_idx, held_out in enumerate(ordered_sources, start=1):
            test_df = dataset_df[sources == held_out]
            train_val_df = dataset_df[sources != held_out]
            if len(test_df) < MIN_TEST_PAIRS:
                logging.warning(
                    "Fold %d/%d holds out '%s', which has only %d pair(s); its metrics will "
                    "be noisy and should not be read as a transfer estimate on their own.",
                    fold_idx,
                    n_folds,
                    held_out,
                    len(test_df),
                )

            frames = self._split_training_sources(
                dataset_df,
                train_val_df,
                test_df,
                self._fold_seed(random_state, fold_idx),
                relative_val_size,
            )
            x_train, x_val, x_test, y_train, y_val, y_test = self._build_xy_triplet(*frames)
            self._log_group_counts(
                f"Leave-source-out fold {fold_idx}/{n_folds} [{held_out}]",
                dataset_df,
                sources,
                frames,
            )
            self._log_source_overlap(frames[0], frames[2])
            self._validate_r2_prerequisites(y_train, y_val, y_test)
            yield fold_idx, n_folds, x_train, x_val, x_test, y_train, y_val, y_test

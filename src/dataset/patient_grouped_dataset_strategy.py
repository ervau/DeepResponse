"""Patient-grouped dataset strategy.

Splits by donor rather than by model, so sibling organoids derived from one
patient never land on both sides of a split. Falls back to ``cell_line_name``
when the response table carries no ``patient_id`` column, which makes the
strategy safe to select on datasets that predate the column.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from config.constants import TEST_SPLIT_RATIO, VALIDATION_SPLIT_RATIO
from src.dataset.base_dataset_strategy import BaseDatasetStrategy

PATIENT_COLUMN = "patient_id"
MIN_UNIQUE_PATIENTS_FOR_SPLIT = 3
MIN_TRAIN_VAL_PATIENTS = 2


class PatientGroupedDatasetStrategy(BaseDatasetStrategy):
    """Dataset strategy that keeps every model of one donor in a single fold."""

    @staticmethod
    def resolve_group_column(dataset_df: pd.DataFrame) -> str:
        """Return the column that identifies a donor, falling back to the model id."""
        if PATIENT_COLUMN in dataset_df.columns:
            missing = dataset_df[PATIENT_COLUMN].isna().sum()
            if missing:
                raise ValueError(
                    f"{missing} row(s) have no {PATIENT_COLUMN}. Fill the column before "
                    "using the patient_grouped split; a blank donor would silently "
                    "become its own group and reintroduce the leak this split prevents."
                )
            return PATIENT_COLUMN
        logging.warning(
            "No %s column in the response table; grouping by cell_line_name instead. "
            "Sibling models from one donor will not be kept together.",
            PATIENT_COLUMN,
        )
        return "cell_line_name"

    def _group_series(self, dataset_df: pd.DataFrame) -> pd.Series:
        return dataset_df[self.resolve_group_column(dataset_df)].astype(str)

    @staticmethod
    def _build_group_split_frames(
        dataset_df: pd.DataFrame,
        groups: pd.Series,
        train_groups,
        val_groups,
        test_groups,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df = dataset_df[groups.isin(train_groups)]
        val_df = dataset_df[groups.isin(val_groups)]
        test_df = dataset_df[groups.isin(test_groups)]
        return train_df, val_df, test_df

    @staticmethod
    def _log_group_counts(prefix: str, dataset_df: pd.DataFrame, groups: pd.Series, frames) -> None:
        train_df, val_df, test_df = frames
        for name, frame in (("Train", train_df), ("Validation", val_df), ("Test", test_df)):
            subset = groups.loc[frame.index]
            logging.info(
                "%s %s - pairs=%d, donors=%d, models=%d",
                prefix,
                name,
                len(frame),
                subset.nunique(),
                frame["cell_line_name"].nunique(),
            )

    def split_dataset(
        self,
        dataset_df: pd.DataFrame,
        random_state: Optional[int],
    ) -> Tuple[pd.DataFrame, ...]:
        """Split into train/validation/test by donor."""
        if self.training_mode == "full":
            return self._full_training_split(dataset_df)

        groups = self._group_series(dataset_df)
        unique_groups = groups.unique()

        logging.info(
            "Patient-grouped split input - donors=%d over %d models and %d pairs",
            len(unique_groups),
            dataset_df["cell_line_name"].nunique(),
            len(dataset_df),
        )
        if len(unique_groups) < MIN_UNIQUE_PATIENTS_FOR_SPLIT:
            raise ValueError(
                "Patient-grouped split requires at least %d donors (found %d)."
                % (MIN_UNIQUE_PATIENTS_FOR_SPLIT, len(unique_groups))
            )

        if self.has_test_split:
            train_groups, test_groups = train_test_split(
                unique_groups,
                test_size=TEST_SPLIT_RATIO,
                random_state=random_state,
            )
            relative_val_size = VALIDATION_SPLIT_RATIO / (1 - TEST_SPLIT_RATIO)
        else:
            train_groups, test_groups = unique_groups, unique_groups[:0]
            relative_val_size = VALIDATION_SPLIT_RATIO
        train_groups, val_groups = train_test_split(
            train_groups,
            test_size=relative_val_size,
            random_state=random_state,
        )

        frames = self._build_group_split_frames(
            dataset_df, groups, train_groups, val_groups, test_groups
        )
        x_train, x_val, x_test, y_train, y_val, y_test = self._build_xy_triplet(*frames)
        self._log_group_counts("Patient-grouped", dataset_df, groups, frames)
        self._validate_r2_prerequisites(
            y_train, y_val, y_test if self.has_test_split else None
        )
        return x_train, x_val, x_test, y_train, y_val, y_test

    def _iter_patient_kfold_splits(
        self,
        dataset_df: pd.DataFrame,
        random_state: Optional[int],
    ) -> Iterator[Tuple[Any, ...]]:
        groups = self._group_series(dataset_df)
        unique_groups = groups.unique()
        requested = max(1, int(self.n_splits))
        n_folds = min(requested, len(unique_groups))
        if n_folds < 2:
            x_train, x_val, x_test, y_train, y_val, y_test = self.split_dataset(
                dataset_df, random_state
            )
            yield 1, 1, x_train, x_val, x_test, y_train, y_val, y_test
            return

        if n_folds != requested:
            logging.warning(
                "Requested n_splits=%d but only %d donors are available. Using n_splits=%d.",
                requested,
                len(unique_groups),
                n_folds,
            )

        relative_val_size = self._relative_val_size_for_kfold(n_folds)
        # GroupKFold is deterministic and takes no random_state; shuffle the donor
        # order ourselves so repeated seeds give genuinely different folds.
        # unique() can hand back a pandas array, which numpy's shuffle does not
        # promise to permute correctly; go through a plain object array.
        shuffled = np.asarray(unique_groups, dtype=object).copy()
        np.random.default_rng(random_state).shuffle(shuffled)
        order = {group: index for index, group in enumerate(shuffled)}
        ordered_groups = groups.map(order).to_numpy()

        splitter = GroupKFold(n_splits=n_folds)
        logging.info(
            "Patient-grouped K-Fold enabled: n_splits=%d over %d donors.",
            n_folds,
            len(unique_groups),
        )

        for fold_idx, (train_val_idx, test_idx) in enumerate(
            splitter.split(dataset_df, groups=ordered_groups), start=1
        ):
            train_val_groups = groups.iloc[train_val_idx].unique()
            test_groups = groups.iloc[test_idx].unique()

            if len(train_val_groups) < MIN_TRAIN_VAL_PATIENTS:
                raise ValueError(
                    f"Fold {fold_idx}/{n_folds} has insufficient train/val donors "
                    f"({len(train_val_groups)})."
                )

            train_groups, val_groups = train_test_split(
                train_val_groups,
                test_size=relative_val_size,
                random_state=self._fold_seed(random_state, fold_idx),
            )

            frames = self._build_group_split_frames(
                dataset_df, groups, train_groups, val_groups, test_groups
            )
            x_train, x_val, x_test, y_train, y_val, y_test = self._build_xy_triplet(*frames)
            self._log_group_counts(
                f"Patient-grouped fold {fold_idx}/{n_folds}", dataset_df, groups, frames
            )

            self._validate_r2_prerequisites(y_train, y_val, y_test)
            yield fold_idx, n_folds, x_train, x_val, x_test, y_train, y_val, y_test

    def _iter_folds(
        self,
        dataset_df: pd.DataFrame,
        random_state: Optional[int],
    ) -> Iterator[Tuple[Any, ...]]:
        """Fold source for :meth:`prepare_dataset`; subclasses override this alone."""
        return self._iter_patient_kfold_splits(dataset_df, random_state)

    def prepare_dataset(
        self,
        dataset_dict: Dict[str, pd.DataFrame],
        _split_type: Optional[str],
        batch_size: int,
        random_state: Optional[int],
    ) -> Iterator[Tuple[Any, ...]]:
        """Prepare train/val/test loaders for patient-grouped folds."""
        dataset_df = self._filter_cells_by_active_mask(dataset_dict["dataset"])

        global_drug_smiles_lookup, global_cell_features_lookup = (
            self.create_drug_cell_dataset(dataset_df)
        )

        for (
            fold_idx,
            n_folds,
            x_train,
            x_val,
            x_test,
            y_train,
            y_val,
            y_test,
        ) in self._iter_folds(dataset_df, random_state):
            y_test_actual = y_test.copy()
            target_col = y_test_actual.columns[0]
            fold_metadata = {"fold_idx": fold_idx, "n_splits": n_folds}

            y_train, y_val, y_test, transform_metadata = self._maybe_apply_target_transform(
                x_train,
                y_train,
                x_val,
                y_val,
                x_test,
                y_test,
            )
            fold_metadata.update(transform_metadata)
            train_auxiliary_targets, auxiliary_metadata = (
                self._build_additive_auxiliary_targets(x_train, y_train)
            )
            fold_metadata.update(auxiliary_metadata)

            train_cell_ids, val_cell_ids, test_cell_ids = self._encode_cell_identities(
                dataset_df,
                x_train,
                x_val,
                x_test,
            )

            train_df = dataset_df.loc[x_train.index]
            train_drug_smiles_lookup, train_cell_features_lookup = (
                self.create_drug_cell_dataset(train_df)
            )
            train_sample_weights = self._compute_train_sample_weights(train_df)

            mean, std = self._compute_cell_feature_stats(train_cell_features_lookup)
            train_cell_features_lookup = self._apply_cell_feature_transform(
                train_cell_features_lookup,
                mean,
                std,
            )
            fold_global_cell_features_lookup = self._apply_cell_feature_transform(
                self._clone_cell_feature_lookup(global_cell_features_lookup),
                mean,
                std,
            )

            (
                (drug_shape, cell_shape),
                train_dataset,
                valid_dataset,
                test_dataset,
                y_test_filtered_with_metadata,
            ) = self._create_parallel_data_loaders(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                x_test=x_test,
                y_test=y_test,
                batch_size=batch_size,
                train_cell_features=train_cell_features_lookup,
                train_drug_smiles=train_drug_smiles_lookup,
                eval_cell_features=fold_global_cell_features_lookup,
                eval_drug_smiles=global_drug_smiles_lookup,
                y_test_actual=y_test_actual,
                train_sample_weights=train_sample_weights,
                train_group_ids=train_cell_ids,
                train_auxiliary_targets=train_auxiliary_targets,
                val_group_ids=val_cell_ids,
                test_group_ids=test_cell_ids,
                val_cell_features=fold_global_cell_features_lookup,
                val_drug_smiles=global_drug_smiles_lookup,
            )
            fold_metadata["test_metadata"] = y_test_filtered_with_metadata.copy()
            fold_metadata["train_targets"] = dataset_df.loc[x_train.index].copy()
            y_test_filtered = y_test_filtered_with_metadata[[target_col]].copy()

            yield (
                drug_shape,
                cell_shape,
            ), train_dataset, valid_dataset, test_dataset, y_test_filtered, fold_metadata

"""Component classes and the adapter layer MLDynED uses to talk to them."""
import numpy as np


def _normalize_indices(indices):
    if indices is None:
        return None
    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("Component indices must be a 1D sequence.")
    return arr


def _project_by_indices(values, indices):
    if indices is None:
        return values

    arr = np.asarray(values)
    if arr.ndim == 1:
        return arr[indices]
    if arr.ndim == 2:
        return arr[:, indices]
    raise ValueError("Expected a 1D sample or 2D batch.")


def _expand_by_indices(values, indices, n_labels, fill_value=0, dtype=None):
    if indices is None:
        return values

    arr = np.asarray(values, dtype=dtype)
    out_dtype = arr.dtype if dtype is None else dtype
    if arr.ndim == 1:
        out = np.full(int(n_labels), fill_value, dtype=out_dtype)
        out[indices] = arr
        return out
    if arr.ndim == 2:
        out = np.full((arr.shape[0], int(n_labels)), fill_value, dtype=out_dtype)
        out[:, indices] = arr
        return out
    raise ValueError("Expected a 1D prediction or 2D prediction batch.")


_UNSET = object()  # sentinel: distinguishes "no y argument" from y=None


class BaseClassifier:
    def __init__(self, feature_indices=None, label_indices=None):
        self.classifier_type = "base"
        self.id: str = ""
        self.feature_indices = _normalize_indices(feature_indices)
        self.label_indices = _normalize_indices(label_indices)

    def project_features(self, x_or_X):
        return _project_by_indices(x_or_X, self.feature_indices)

    def project_labels(self, y_or_Y):
        return _project_by_indices(y_or_Y, self.label_indices)

    def fit(self, X, Y):
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError

    def predict_proba(self, x):
        raise NotImplementedError

    def partial_fit(self, x, y):
        raise NotImplementedError

    def predict_batch(self, X):
        return np.array([self.predict(x) for x in X])

    def predict_proba_batch(self, X):
        return np.array([self.predict_proba(x) for x in X])


class MLSAkNNClassifier(BaseClassifier):
    def __init__(self, max_window_size=500, min_window_size=50,
                 penalty=1.0, reduction_ratio=0.5, metric='subset_accuracy',
                 k_history_size=100, feature_indices=None, label_indices=None):
        super().__init__(feature_indices, label_indices)
        self.classifier_type = "MLSAkNN"
        from MLSAkNN import MLSAkNN
        self.model = MLSAkNN(
            max_window_size=max_window_size,
            min_window_size=min_window_size,
            penalty=penalty,
            reduction_ratio=reduction_ratio,
            metric=metric,
            k_history_size=k_history_size
        )

    def fit(self, X, Y):
        for x, y in zip(X, Y):
            self.model.partial_fit(self.project_features(x), self.project_labels(y))

    def partial_fit(self, x, y):
        self.model.partial_fit(self.project_features(x), self.project_labels(y))

    def predict(self, x):
        return self.model.predict(self.project_features(x))

    def predict_proba(self, x):
        return np.asarray(self.model.predict_proba(self.project_features(x)), dtype=np.float64)


class ComponentAdapterMixin:
    """Projection-aware calls into components and global-space expansion."""

    def _component_label_indices(self, classifier):
        if classifier.label_indices is None:
            return np.arange(self.n_labels, dtype=np.int64)
        return np.asarray(classifier.label_indices, dtype=np.int64)

    def _component_feature_view(self, classifier, x_or_X):
        return _project_by_indices(x_or_X, classifier.feature_indices)

    def _component_label_view(self, classifier, y_or_Y):
        return _project_by_indices(y_or_Y, classifier.label_indices)

    def _call_component_unprojected(self, classifier, method_name, x_or_X,
                                    y_or_Y=_UNSET):
        """Call a component method on pre-projected data, with the component's
        own projection temporarily disabled to avoid double projection."""
        args = [self._component_feature_view(classifier, x_or_X)]
        if y_or_Y is not _UNSET:
            args.append(self._component_label_view(classifier, y_or_Y))
        feature_indices = classifier.feature_indices
        label_indices = classifier.label_indices
        classifier.feature_indices = None
        classifier.label_indices = None
        try:
            return getattr(classifier, method_name)(*args)
        finally:
            classifier.feature_indices = feature_indices
            classifier.label_indices = label_indices

    def _fit_component(self, classifier, X, Y):
        return self._call_component_unprojected(classifier, 'fit', X, Y)

    def _partial_fit_component(self, classifier, x, y):
        return self._call_component_unprojected(classifier, 'partial_fit', x, y)

    def _expand_component_output(self, classifier, values, fill_value=0.0,
                                 dtype=np.float64):
        arr = np.asarray(values, dtype=dtype)
        label_indices = classifier.label_indices
        if label_indices is None:
            expected = self.n_labels
            if arr.ndim in (1, 2) and arr.shape[-1] != expected:
                raise ValueError(
                    f"{classifier.id} returned {arr.shape[-1]} labels; expected {expected}."
                )
            return arr

        label_indices = np.asarray(label_indices, dtype=np.int64)
        local_size = len(label_indices)
        if arr.ndim not in (1, 2):
            raise ValueError("Expected a 1D or 2D component output.")
        if arr.shape[-1] != local_size:
            raise ValueError(
                f"{classifier.id} returned {arr.shape[-1]} labels; expected "
                f"{local_size} local labels."
            )
        return _expand_by_indices(
            arr,
            label_indices,
            self.n_labels,
            fill_value=fill_value,
            dtype=dtype
        )

    def _component_output_global(self, classifier, method_name, x_or_X,
                                 fill_value, dtype, batch):
        local = self._call_component_unprojected(classifier, method_name, x_or_X)
        arr = np.asarray(local, dtype=dtype)
        if not batch:
            arr = arr.ravel()
        out = self._expand_component_output(
            classifier, arr, fill_value=fill_value, dtype=dtype
        )
        if batch and out.ndim != 2:
            raise ValueError(f"{classifier.id} batch output must be 2D.")
        return out, self._component_label_mask(classifier)

    def _component_predict_global(self, classifier, x):
        return self._component_output_global(
            classifier, 'predict', x, 0, np.int32, batch=False)

    def _component_predict_batch_global(self, classifier, X):
        return self._component_output_global(
            classifier, 'predict_batch', X, 0, np.int32, batch=True)

    def _component_predict_proba_global(self, classifier, x):
        return self._component_output_global(
            classifier, 'predict_proba', x, 0.0, np.float64, batch=False)

    def _component_predict_proba_batch_global(self, classifier, X):
        return self._component_output_global(
            classifier, 'predict_proba_batch', X, 0.0, np.float64, batch=True)

    def _full_or_index_mask(self, indices, universe_size):
        if universe_size is None:
            if indices is None:
                return np.ones(0, dtype=bool)
            indices_arr = np.asarray(indices, dtype=np.int64)
            if len(indices_arr) == 0:
                return np.zeros(0, dtype=bool)
            universe_size = int(np.max(indices_arr) + 1)

        mask = np.zeros(int(universe_size), dtype=bool)
        if indices is None:
            mask[:] = True
        else:
            mask[np.asarray(indices, dtype=np.int64)] = True
        return mask

    def _component_feature_mask(self, classifier):
        universe_size = self.n_features
        if universe_size is None and classifier.feature_indices is not None:
            universe_size = int(np.max(classifier.feature_indices) + 1)
        return self._full_or_index_mask(classifier.feature_indices, universe_size)

    def _component_label_mask(self, classifier):
        return self._full_or_index_mask(classifier.label_indices, self.n_labels)

    def _component_metric_views(self, classifier, y_true, y_pred):
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        label_indices = classifier.label_indices
        if label_indices is None:
            return y_true_arr, y_pred_arr

        label_indices = np.asarray(label_indices, dtype=np.int64)
        y_true_view = y_true_arr[label_indices]
        if y_pred_arr.shape[0] == self.n_labels:
            y_pred_view = y_pred_arr[label_indices]
        else:
            y_pred_view = y_pred_arr
        return y_true_view, y_pred_view

"""Pairwise component similarity: error overlap in time, feature/label overlap."""
import numpy as np


class SimilarityMixin:
    """Similarity terms and the cached combined score used by MMR."""

    def _mask_jaccard(self, mask1, mask2):
        mask1 = np.asarray(mask1, dtype=bool)
        mask2 = np.asarray(mask2, dtype=bool)
        if mask1.shape[0] != mask2.shape[0]:
            n = max(mask1.shape[0], mask2.shape[0])
            padded1 = np.zeros(n, dtype=bool)
            padded2 = np.zeros(n, dtype=bool)
            padded1[:mask1.shape[0]] = mask1
            padded2[:mask2.shape[0]] = mask2
            mask1, mask2 = padded1, padded2

        union = np.sum(mask1 | mask2)
        if union == 0:
            return 1.0
        return float(np.sum(mask1 & mask2) / union)

    def _component_feature_overlap(self, clf1, clf2):
        if self.n_features is None and (
            clf1.feature_indices is None or clf2.feature_indices is None
        ):
            if clf1.feature_indices is None and clf2.feature_indices is None:
                return 1.0
            known = (
                clf2.feature_indices if clf1.feature_indices is None
                else clf1.feature_indices
            )
            if known is None or len(known) == 0:
                return 1.0
            universe_size = int(np.max(known) + 1)
            mask1 = self._full_or_index_mask(clf1.feature_indices, universe_size)
            mask2 = self._full_or_index_mask(clf2.feature_indices, universe_size)
            return self._mask_jaccard(mask1, mask2)

        return self._mask_jaccard(
            self._component_feature_mask(clf1),
            self._component_feature_mask(clf2)
        )

    def _component_label_overlap(self, clf1, clf2):
        return self._mask_jaccard(
            self._component_label_mask(clf1),
            self._component_label_mask(clf2)
        )

    def _aligned_error_arrays(self, hist1, hist2):
        """Pair up error vectors that were recorded on the same samples.

        Histories hold (sample_counter, error_vector) entries. Components enter
        and leave the active ensemble at different times, so their deques can
        cover different stretches of the stream; only timestamps present in
        both histories are comparable.
        """
        lookup = {counter: vec for counter, vec in hist2}
        pairs = [(vec, lookup[counter]) for counter, vec in hist1 if counter in lookup]
        if not pairs:
            return None, None

        # _component_error_vector always emits global-length vectors, so these
        # stack to (n_shared, n_labels) directly.
        arr1 = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
        arr2 = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
        return arr1, arr2

    def _recent_error_similarity(self, clf1, clf2):
        hist1 = self.error_history.get(clf1.id, [])
        hist2 = self.error_history.get(clf2.id, [])

        arr1, arr2 = self._aligned_error_arrays(hist1, hist2)
        if arr1 is None or arr1.shape[0] < 10:
            return 0.3 if clf1.classifier_type == clf2.classifier_type else 0.1

        shared_labels = self._component_label_mask(clf1) & self._component_label_mask(clf2)
        if not np.any(shared_labels):
            return 0.0

        mean_hamming_dist = np.mean(arr1[:, shared_labels] != arr2[:, shared_labels])
        return float(np.clip(1.0 - mean_hamming_dist, 0.0, 1.0))

    def _similarity_weights(self):
        weights = np.array([
            self.error_similarity_weight,
            self.feature_overlap_weight if self.use_feature_overlap_similarity else 0.0,
            self.label_overlap_weight if self.use_label_overlap_similarity else 0.0
        ], dtype=np.float64)
        weights = np.maximum(weights, 0.0)
        total = float(np.sum(weights))
        if total == 0.0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return weights / total

    def _similarity(self, clf1, clf2):
        id1, id2 = clf1.id, clf2.id
        
        cache_key = (min(id1, id2), max(id1, id2))  # Symmetric key
        if cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]

        error_sim = self._recent_error_similarity(clf1, clf2)
        feature_overlap = self._component_feature_overlap(clf1, clf2)
        label_overlap = self._component_label_overlap(clf1, clf2)
        weights = self._similarity_weights()
        sim = float(np.dot(weights, [error_sim, feature_overlap, label_overlap]))
        sim = float(np.clip(sim, 0.0, 1.0))

        self._similarity_cache[cache_key] = sim
        return sim

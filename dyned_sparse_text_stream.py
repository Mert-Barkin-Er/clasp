"""Stream the zero-based sparse multilabel text format used by full Eurlex.

The first line is ``n_rows n_features n_labels``. Each subsequent line starts
with comma-separated positive label indices, followed by ``index:value``
feature entries. A row without labels may start directly with its features;
an empty line represents an example with no labels and no nonzero features.
Dimensions come from the header, including labels never seen in the data.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SparseTextSchema:
    n_rows: int
    n_features: int
    n_labels: int


def _nonnegative_integer(value, kind):
    if not value or not value.isascii() or not value.isdecimal():
        raise ValueError("%s must be a nonnegative integer: %r" % (kind, value))
    return int(value)


def _parse_header(line):
    fields = line.split()
    if len(fields) != 3:
        raise ValueError("expected header: n_rows n_features n_labels")
    n_rows, n_features, n_labels = (
        _nonnegative_integer(value, "header dimension") for value in fields
    )
    if n_features == 0 or n_labels == 0:
        raise ValueError("feature and label dimensions must be positive")
    return SparseTextSchema(n_rows, n_features, n_labels)


def inspect_sparse_text_schema(path):
    """Read declared dimensions without scanning or inferring observed labels."""
    with open(path, "r", encoding="utf-8") as stream:
        try:
            return _parse_header(stream.readline())
        except ValueError as error:
            raise ValueError("%s:1: %s" % (path, error)) from error


def _decode_row(line, schema):
    fields = line.split()
    features = np.zeros(schema.n_features, dtype=np.float64)
    labels = np.zeros(schema.n_labels, dtype=np.int8)
    feature_start = 0
    if fields and ":" not in fields[0]:
        feature_start = 1
        for label in fields[0].split(","):
            index = _nonnegative_integer(label, "label index")
            if index >= schema.n_labels:
                raise ValueError("label index %d is out of range [0, %d)" % (
                    index, schema.n_labels,
                ))
            if labels[index]:
                raise ValueError("duplicate label index %d" % index)
            labels[index] = 1

    seen_features = set()
    for feature in fields[feature_start:]:
        index_text, separator, value_text = feature.partition(":")
        if not separator:
            raise ValueError("feature entry must be index:value: %r" % feature)
        index = _nonnegative_integer(index_text, "feature index")
        if index >= schema.n_features:
            raise ValueError("feature index %d is out of range [0, %d)" % (
                index, schema.n_features,
            ))
        if index in seen_features:
            raise ValueError("duplicate feature index %d" % index)
        seen_features.add(index)
        try:
            value = float(value_text)
        except ValueError as error:
            raise ValueError("invalid feature value %r" % value_text) from error
        if not math.isfinite(value):
            raise ValueError("feature values must be finite")
        features[index] = value
    return features, labels


def iter_sparse_text_rows(path, schema=None):
    """Yield float64 feature vectors and int8 binary vectors one row at a time.

    Exhaust the iterator to validate the declared row count. If supplied,
    ``schema`` must match this file's entire header; inspect the train and test
    files separately because their row counts normally differ.
    """
    if schema is not None and not isinstance(schema, SparseTextSchema):
        raise TypeError("schema must be a SparseTextSchema")
    with open(path, "r", encoding="utf-8") as stream:
        try:
            declared = _parse_header(stream.readline())
        except ValueError as error:
            raise ValueError("%s:1: %s" % (path, error)) from error
        if schema is not None and schema != declared:
            raise ValueError("%s: header does not match supplied schema" % path)
        schema = declared
        count = 0
        for line_number, line in enumerate(stream, start=2):
            if count >= schema.n_rows:
                raise ValueError("%s:%d: more rows than declared (%d)" % (
                    path, line_number, schema.n_rows,
                ))
            try:
                row = _decode_row(line, schema)
            except ValueError as error:
                raise ValueError("%s:%d: %s" % (path, line_number, error)) from error
            count += 1
            yield row
        if count != schema.n_rows:
            raise ValueError("%s: expected %d rows, received %d" % (
                path, schema.n_rows, count,
            ))


def validate_sparse_text_file(path, schema=None):
    """Validate every row and return small, JSON-compatible dataset statistics."""
    if schema is None:
        schema = inspect_sparse_text_schema(path)
    observed = np.zeros(schema.n_labels, dtype=bool)
    positive_labels = nonzero_features = empty_label_rows = empty_feature_rows = 0
    rows = 0
    for features, labels in iter_sparse_text_rows(path, schema):
        rows += 1
        label_count = int(np.count_nonzero(labels))
        feature_count = int(np.count_nonzero(features))
        observed |= labels.astype(bool)
        positive_labels += label_count
        nonzero_features += feature_count
        empty_label_rows += int(label_count == 0)
        empty_feature_rows += int(feature_count == 0)
    observed_count = int(np.count_nonzero(observed))
    return {
        "n_rows": rows,
        "n_features": schema.n_features,
        "n_labels": schema.n_labels,
        "observed_labels": observed_count,
        "labels_never_observed": schema.n_labels - observed_count,
        "positive_label_assignments": positive_labels,
        "mean_labels_per_row": positive_labels / rows if rows else 0.0,
        "nonzero_features": nonzero_features,
        "mean_nonzero_features_per_row": nonzero_features / rows if rows else 0.0,
        "empty_label_rows": empty_label_rows,
        "empty_feature_rows": empty_feature_rows,
    }

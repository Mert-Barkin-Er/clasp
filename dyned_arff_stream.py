"""Streaming ARFF schema inspection and row decoding without densifying files."""

from __future__ import division

import csv
import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArffSchema:
    relation: str
    attribute_names: tuple
    attribute_types: tuple
    feature_indices: tuple
    label_indices: tuple

    @property
    def feature_names(self):
        return tuple(self.attribute_names[index] for index in self.feature_indices)

    @property
    def label_names(self):
        return tuple(self.attribute_names[index] for index in self.label_indices)

    @property
    def n_features(self):
        return len(self.feature_indices)

    @property
    def n_labels(self):
        return len(self.label_indices)

    @property
    def all_features_binary(self):
        """Whether every feature is declared as a nominal {0, 1} field."""
        return all(
            _is_binary_type(self.attribute_types[index])
            for index in self.feature_indices
        )


def _unquote(value):
    value = str(value).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _attribute(line):
    match = re.match(
        r"@attribute\s+('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\S+)\s+(.+)",
        line,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError("Could not parse ARFF attribute: %s" % line)
    name = _unquote(match.group(1))
    raw_type = match.group(2).strip()
    if raw_type.startswith("{") and raw_type.endswith("}"):
        values = next(csv.reader([raw_type[1:-1]], skipinitialspace=True))
        return name, tuple(_unquote(value) for value in values)
    return name, raw_type.lower()


def _relation_label_count(relation, n_attributes):
    """Return a signed label count: positive=first, negative=last."""
    relation = _unquote(relation)
    reorder = re.search(
        r"Reorder-R(\d+)-(\d+),1-(\d+)", relation, flags=re.IGNORECASE
    )
    if reorder is not None:
        start, end, _ = (int(value) for value in reorder.groups())
        count = end - start + 1
        if 0 < count < n_attributes:
            return count
    class_count = re.search(
        r"(?:^|[\s:])-C\s+(-?\d+)(?:\D|$)",
        relation,
        flags=re.IGNORECASE,
    )
    if class_count is not None:
        signed_count = int(class_count.group(1))
        if 0 < abs(signed_count) < n_attributes:
            return signed_count
    return None


def _is_binary_type(attribute_type):
    if not isinstance(attribute_type, tuple):
        return False
    return {_unquote(value) for value in attribute_type} == {"0", "1"}


def _infer_columns(relation, names, types):
    signed_count = _relation_label_count(relation, len(names))
    if signed_count is not None:
        count = abs(signed_count)
        if signed_count > 0:
            label_indices = tuple(range(count))
            feature_indices = tuple(range(count, len(names)))
        else:
            split = len(names) - count
            feature_indices = tuple(range(split))
            label_indices = tuple(range(split, len(names)))
        return feature_indices, label_indices

    named_labels = tuple(
        index for index, name in enumerate(names)
        if re.match(r"^(class|label)[-_]?\d", name, re.IGNORECASE)
    )
    if named_labels and len(named_labels) < len(names):
        label_set = set(named_labels)
        return (
            tuple(index for index in range(len(names)) if index not in label_set),
            named_labels,
        )

    binary = tuple(
        index for index, attribute_type in enumerate(types)
        if _is_binary_type(attribute_type)
    )
    nonbinary = tuple(index for index in range(len(names)) if index not in set(binary))
    if binary and nonbinary:
        return nonbinary, binary

    cluster_features = tuple(
        index for index, name in enumerate(names)
        if re.match(r"^Cluster\d+$", name, re.IGNORECASE)
    )
    if cluster_features and len(cluster_features) < len(names):
        feature_set = set(cluster_features)
        return (
            cluster_features,
            tuple(index for index in range(len(names)) if index not in feature_set),
        )
    raise ValueError("Could not infer both feature and label columns from ARFF header")


def inspect_arff_schema(path):
    relation = ""
    names = []
    types = []
    found_data = False
    with open(path, "r", encoding="utf-8", errors="ignore") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            lower = line.lower()
            if lower.startswith("@relation"):
                fields = line.split(None, 1)
                relation = fields[1].strip() if len(fields) == 2 else ""
            elif lower.startswith("@attribute"):
                name, attribute_type = _attribute(line)
                names.append(name)
                types.append(attribute_type)
            elif lower.startswith("@data"):
                found_data = True
                break
    if not found_data:
        raise ValueError("ARFF file has no @data section")
    if not names:
        raise ValueError("ARFF file has no attributes")
    feature_indices, label_indices = _infer_columns(relation, names, types)
    if not feature_indices or not label_indices:
        raise ValueError("ARFF schema must contain features and labels")
    return ArffSchema(
        relation=relation,
        attribute_names=tuple(names),
        attribute_types=tuple(types),
        feature_indices=tuple(feature_indices),
        label_indices=tuple(label_indices),
    )


def _raw_rows(path, n_attributes):
    in_data = False
    with open(path, "r", encoding="utf-8", errors="ignore") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                continue
            try:
                if line.startswith("{") and line.endswith("}"):
                    row = ["0"] * n_attributes
                    content = line[1:-1].strip()
                    if content:
                        items = next(csv.reader([content], skipinitialspace=True))
                        for item in items:
                            index_text, separator, value = item.strip().partition(" ")
                            if not separator:
                                raise ValueError("sparse item has no value")
                            index = int(index_text)
                            if index < 0 or index >= n_attributes:
                                raise ValueError("sparse attribute index is out of range")
                            row[index] = value.strip()
                else:
                    row = next(csv.reader([line], skipinitialspace=True))
                    # Some stream generators terminate dense ARFF rows with a
                    # comma.  csv.reader represents that delimiter as one
                    # additional empty field even though the ARFF header does
                    # not declare another attribute.
                    if (
                        line.endswith(",")
                        and len(row) == n_attributes + 1
                        and row[-1] == ""
                    ):
                        row.pop()
                    if len(row) != n_attributes:
                        raise ValueError(
                            "expected %d values, received %d"
                            % (n_attributes, len(row))
                        )
            except Exception as error:
                raise ValueError(
                    "Invalid ARFF data row at line %d: %s" % (line_number, error)
                )
            yield row


def _feature_value(raw_value, attribute_type, dynamic_map):
    value = _unquote(raw_value)
    if value in {"", "?"}:
        return 0.0
    if isinstance(attribute_type, tuple):
        choices = {_unquote(item): index for index, item in enumerate(attribute_type)}
        if value not in choices:
            raise ValueError("unknown nominal value %r" % value)
        return float(choices[value])
    if attribute_type in {"numeric", "real", "integer"}:
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("feature values must be finite")
        return number
    if value not in dynamic_map:
        dynamic_map[value] = len(dynamic_map)
    return float(dynamic_map[value])


def _label_value(raw_value):
    value = _unquote(raw_value)
    if value in {"", "?"}:
        return 0
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("label values must be binary")
    if not np.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError("label values must be binary")
    return int(number)


def iter_arff_rows(path, schema=None):
    """Yield one numeric feature vector and binary label vector at a time."""
    if schema is None:
        schema = inspect_arff_schema(path)
    if not isinstance(schema, ArffSchema):
        raise TypeError("schema must be an ArffSchema")
    dynamic_maps = {index: {} for index in schema.feature_indices}
    for row_number, row in enumerate(
        _raw_rows(path, len(schema.attribute_names)), start=1
    ):
        try:
            features = np.asarray([
                _feature_value(
                    row[index], schema.attribute_types[index], dynamic_maps[index]
                )
                for index in schema.feature_indices
            ], dtype=np.float64)
            labels = np.asarray([
                _label_value(row[index]) for index in schema.label_indices
            ], dtype=np.int8)
        except Exception as error:
            raise ValueError("Could not decode ARFF data row %d: %s" % (
                row_number, error
            ))
        yield features, labels


__all__ = ["ArffSchema", "inspect_arff_schema", "iter_arff_rows"]

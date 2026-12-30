# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Tests for NeoN input system Python bindings."""

import pytest
import neon


# TokenList Tests
def test_token_list_construction_empty():
    """Test empty TokenList construction."""
    token_list = neon.TokenList()
    assert token_list.empty()
    assert token_list.size() == 0


def test_token_list_insert_operations():
    """Test insert operations."""
    token_list = neon.TokenList()

    # Insert different types
    token_list.insert_int(42)
    token_list.insert_double(3.14)
    token_list.insert_string("hello")
    token_list.insert_bool(True)

    assert token_list.size() == 4
    assert not token_list.empty()


def test_token_list_basic_operations():
    """Test basic TokenList operations."""
    token_list = neon.TokenList()

    # Insert some values
    token_list.insert_int(1)
    token_list.insert_int(2)
    token_list.insert_int(3)

    assert token_list.size() == 3

    # Remove middle element
    token_list.remove(1)
    assert token_list.size() == 2


def test_token_list_get_int():
    """Test typed get method for integers."""
    token_list = neon.TokenList()
    token_list.insert_int(42)
    token_list.insert_int(100)

    value1 = token_list.get_int(0)
    value2 = token_list.get_int(1)

    assert value1 == 42
    assert value2 == 100


def test_token_list_get_double():
    """Test typed get method for doubles."""
    token_list = neon.TokenList()
    token_list.insert_double(3.14)
    token_list.insert_double(2.71)

    value1 = token_list.get_double(0)
    value2 = token_list.get_double(1)

    assert abs(value1 - 3.14) < 1e-10
    assert abs(value2 - 2.71) < 1e-10


def test_token_list_get_string():
    """Test typed get method for strings."""
    token_list = neon.TokenList()
    token_list.insert_string("hello")
    token_list.insert_string("world")

    value1 = token_list.get_string(0)
    value2 = token_list.get_string(1)

    assert value1 == "hello"
    assert value2 == "world"


def test_token_list_get_bool():
    """Test typed get method for booleans."""
    token_list = neon.TokenList()
    token_list.insert_bool(True)
    token_list.insert_bool(False)

    value1 = token_list.get_bool(0)
    value2 = token_list.get_bool(1)

    assert value1 is True
    assert value2 is False


def test_token_list_repr():
    """Test string representation."""
    token_list = neon.TokenList()
    repr_str = repr(token_list)
    assert "TokenList" in repr_str
    assert "size=0" in repr_str


# Dictionary Tests
def test_dictionary_construction_empty():
    """Test empty Dictionary construction."""
    dictionary = neon.Dictionary()
    assert dictionary.empty()
    assert dictionary.size() == 0


def test_dictionary_insert_operations():
    """Test insert operations."""
    dictionary = neon.Dictionary()

    # Insert different types
    dictionary.insert_int("age", 25)
    dictionary.insert_double("pi", 3.14159)
    dictionary.insert_string("name", "NeoN")
    dictionary.insert_bool("active", True)

    assert dictionary.size() == 4
    assert not dictionary.empty()


def test_dictionary_contains_operation():
    """Test contains operation."""
    dictionary = neon.Dictionary()
    dictionary.insert_int("key1", 42)
    dictionary.insert_string("key2", "value")

    assert dictionary.contains("key1")
    assert dictionary.contains("key2")
    assert not dictionary.contains("nonexistent")


def test_dictionary_remove_operation():
    """Test remove operation."""
    dictionary = neon.Dictionary()
    dictionary.insert_int("key1", 42)
    dictionary.insert_string("key2", "value")

    assert dictionary.size() == 2
    dictionary.remove("key1")
    assert dictionary.size() == 1
    assert not dictionary.contains("key1")
    assert dictionary.contains("key2")


def test_dictionary_typed_get_methods():
    """Test typed get methods."""
    dictionary = neon.Dictionary()
    dictionary.insert_int("age", 30)
    dictionary.insert_double("height", 175.5)
    dictionary.insert_string("name", "Alice")
    dictionary.insert_bool("married", False)

    assert dictionary.get_int("age") == 30
    assert abs(dictionary.get_double("height") - 175.5) < 1e-10
    assert dictionary.get_string("name") == "Alice"
    assert dictionary.get_bool("married") is False


def test_dictionary_keys_method():
    """Test keys() method."""
    dictionary = neon.Dictionary()
    dictionary.insert_int("key1", 1)
    dictionary.insert_string("key2", "value")
    dictionary.insert_bool("key3", True)

    keys = dictionary.keys()
    assert len(keys) == 3
    assert "key1" in keys
    assert "key2" in keys
    assert "key3" in keys


def test_dictionary_repr():
    """Test string representation."""
    dictionary = neon.Dictionary()
    repr_str = repr(dictionary)
    assert "Dictionary" in repr_str
    assert "size=0" in repr_str


def test_dictionary_token_list_round_trip():
    """Insert a TokenList into a Dictionary and read it back."""
    scheme = neon.TokenList(["Gauss", "linear"])
    scheme.insert_int(2)

    dictionary = neon.Dictionary()
    dictionary.insert_token_list("div(phi,U)", scheme)

    assert "div(phi,U)" in dictionary

    retrieved = dictionary.get_token_list("div(phi,U)")
    assert retrieved.size() == 3
    assert retrieved.get_string(0) == "Gauss"
    assert retrieved.get_string(1) == "linear"
    assert retrieved.get_int(2) == 2


def test_dictionary_token_list_copy_semantics():
    """get_token_list returns a copy, so mutating it leaves the Dictionary untouched."""
    dictionary = neon.Dictionary()
    dictionary.insert_token_list("interpolation", neon.TokenList(["upwind"]))

    retrieved = dictionary.get_token_list("interpolation")
    retrieved.insert_string("limited")
    assert retrieved.size() == 2

    assert dictionary.get_token_list("interpolation").size() == 1

    # inserting a TokenList also stores a copy
    scheme = neon.TokenList(["linear"])
    dictionary.insert_token_list("laplacian", scheme)
    scheme.insert_string("corrected")
    assert dictionary.get_token_list("laplacian").size() == 1


def test_dictionary_get_token_list_missing_key():
    dictionary = neon.Dictionary()
    with pytest.raises(Exception):
        dictionary.get_token_list("does-not-exist")


def test_dictionary_vec3():
    d = neon.Dictionary()
    d.insert_vec3("U", neon.Vec3(1.0, 2.0, 3.0))
    assert d.contains("U")
    assert d.get_vec3("U") == neon.Vec3(1.0, 2.0, 3.0)


# Type queries and typed-get errors
def _typed_dictionary():
    d = neon.Dictionary()
    d.insert_int("n", 2)
    d.insert_double("tol", 1e-6)
    d.insert_string("solver", "PCG")
    d.insert_bool("flag", True)
    d.insert_vec3("U", neon.Vec3(1.0, 2.0, 3.0))
    d.insert_token_list("scheme", neon.TokenList(["Gauss", "linear"]))
    d.insert_dict("sub", neon.Dictionary())
    return d


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("n", "int"),
        ("tol", "double"),
        ("solver", "string"),
        ("flag", "bool"),
        ("U", "Vec3"),
        ("scheme", "TokenList"),
        ("sub", "Dictionary"),
    ],
)
def test_dictionary_entry_type(key, expected):
    assert _typed_dictionary().entryType(key) == expected


def test_dictionary_entry_type_missing_key_raises_key_error():
    with pytest.raises(KeyError):
        neon.Dictionary().entryType("missing")


def test_dictionary_is_dict():
    d = _typed_dictionary()
    assert d.isDict("sub")
    assert not d.isDict("n")
    assert not d.isDict("missing")


@pytest.mark.parametrize(
    "getter",
    ["get_int", "get_double", "get_bool", "get_vec3", "get_token_list"],
)
def test_dictionary_wrong_typed_get_raises_type_error_silently(getter, capfd):
    d = _typed_dictionary()
    with pytest.raises(TypeError, match="is a string"):
        getattr(d, getter)("solver")
    assert capfd.readouterr().err == ""


def test_dictionary_get_missing_key_raises_key_error_silently(capfd):
    with pytest.raises(KeyError):
        neon.Dictionary().get_int("missing")
    assert capfd.readouterr().err == ""


def test_token_list_type_name():
    tokens = neon.TokenList()
    tokens.insert_int(1)
    tokens.insert_double(2.0)
    tokens.insert_string("linear")
    tokens.insert_bool(False)
    assert [tokens.type_name(i) for i in range(tokens.size())] == [
        "int",
        "double",
        "string",
        "bool",
    ]


def test_token_list_type_name_out_of_range_raises_index_error():
    with pytest.raises(IndexError):
        neon.TokenList().type_name(0)


def test_token_list_wrong_typed_get_raises_type_error_silently(capfd):
    tokens = neon.TokenList(["linear"])
    with pytest.raises(TypeError, match="is a string"):
        tokens.get_int(0)
    with pytest.raises(IndexError):
        tokens.get_string(1)
    assert capfd.readouterr().err == ""


# d.get[T]
@pytest.mark.parametrize(
    ("key", "typ", "expected"),
    [
        ("n", int, 2),
        ("n", float, 2.0),
        ("tol", float, 1e-6),
        ("solver", str, "PCG"),
        ("flag", bool, True),
    ],
)
def test_dictionary_get_typed(key, typ, expected):
    value = _typed_dictionary().get[typ](key)
    assert value == expected
    assert type(value) is typ


def test_dictionary_get_typed_neon_types():
    d = _typed_dictionary()
    assert d.get[neon.Vec3]("U") == neon.Vec3(1.0, 2.0, 3.0)
    assert d.get[neon.TokenList]("scheme").size() == 2
    assert d.get[list[str]]("scheme") == ["Gauss", "linear"]
    assert isinstance(d.get[neon.Dictionary]("sub"), neon.Dictionary)


def test_dictionary_get_typed_sub_dict_stays_live():
    d = _typed_dictionary()
    d.get[neon.Dictionary]("sub").insert_int("m", 3)
    assert d.subDict("sub").get_int("m") == 3


def test_dictionary_get_bool_parses_switch_words():
    d = neon.Dictionary()
    d.insert_string("on", "yes")
    d.insert_string("off", "no")
    assert d.get[bool]("on") is True
    assert d.get[bool]("off") is False


def test_dictionary_get_or_default_replaces_missing_key():
    d = _typed_dictionary()
    assert d.getOrDefault[int]("missing", 1) == 1
    assert d.getOrDefault[int]("n", 1) == 2
    assert d.getOrDefault[str]("missing", None) is None
    assert d.getOrDefault[int]("missing", default_value=3) == 3


def test_dictionary_get_or_default_wrong_type_raises_type_error():
    with pytest.raises(TypeError):
        _typed_dictionary().getOrDefault[int]("solver", 1)


def test_dictionary_get_takes_no_default():
    with pytest.raises(TypeError):
        _typed_dictionary().get[int]("missing", 1)


@pytest.mark.parametrize(
    ("key", "typ"),
    [
        ("solver", int),
        ("solver", bool),
        ("tol", int),
        ("sub", float),
        ("n", neon.Dictionary),
        ("solver", list[str]),
    ],
)
def test_dictionary_get_wrong_type_raises_type_error_silently(key, typ, capfd):
    with pytest.raises(TypeError):
        _typed_dictionary().get[typ](key)
    assert capfd.readouterr().err == ""


def test_dictionary_get_missing_key_raises_key_error():
    with pytest.raises(KeyError):
        _typed_dictionary().get[int]("missing")


def test_dictionary_get_unsupported_type_raises_type_error():
    with pytest.raises(TypeError, match="does not support"):
        _typed_dictionary().get[complex]("n")


def test_dictionary_get_str_keeps_embedded_nul():
    d = neon.Dictionary()
    d.insert_string("s", "left\0right")
    d.insert_token_list("words", neon.TokenList(["a\0b", "c"]))
    assert d.get[str]("s") == "left\0right"
    assert d.get[list[str]]("words") == ["a\0b", "c"]


# Dictionary from a Python dict
def test_dictionary_from_a_python_dict():
    sub = neon.Dictionary({"n": 1})
    d = neon.Dictionary(
        {
            "flag": True,
            "n": 3,
            "tol": 1e-6,
            "scheme": "linear",
            "U": neon.Vec3(1.0, 2.0, 3.0),
            "tokens": neon.TokenList(["a", "b"]),
            "sub": sub,
        }
    )
    assert d.size() == 7
    # a bool is not stored as an int, nor an int as a double
    assert d.entryType("flag") == "bool"
    assert d.get_bool("flag") is True
    assert d.entryType("n") == "int"
    assert d.get_int("n") == 3
    assert d.get_double("tol") == 1e-6
    assert d.get_string("scheme") == "linear"
    assert d.get_vec3("U") == neon.Vec3(1.0, 2.0, 3.0)
    assert d.get_token_list("tokens").get_string(1) == "b"
    # a Dictionary is copied
    sub.insert_int("n", 2)
    assert d.subDict("sub").get_int("n") == 1


def test_dictionary_from_a_nested_python_dict():
    d = neon.Dictionary(
        {"divSchemes": {"div(phi,U)": ["Gauss", "limitedLinear", 0.5, 1, True]}, "a": {"b": {"c": 1}}}
    )
    tokens = d.subDict("divSchemes").get_token_list("div(phi,U)")
    assert [tokens.type_name(i) for i in range(tokens.size())] == [
        "string",
        "string",
        "double",
        "int",
        "bool",
    ]
    assert tokens.get_double(2) == 0.5
    assert d.subDict("a").subDict("b").get_int("c") == 1


def test_dictionary_from_an_empty_dict():
    assert neon.Dictionary({}).empty()


@pytest.mark.parametrize(
    "value",
    [None, (1, 2), 1j, b"linear", 2**40, {"bad": None}, [1.0, None]],
    ids=["None", "tuple", "complex", "bytes", "large_int", "nested", "in_list"],
)
def test_dictionary_names_the_key_of_an_unsupported_value(value):
    with pytest.raises(TypeError, match="key 'bad'"):
        neon.Dictionary({"good": 1, "bad": value})


def test_dictionary_keys_must_be_strings():
    with pytest.raises(TypeError, match="must be str, not 1"):
        neon.Dictionary({1: "a"})


def test_dictionary_takes_numpy_scalars():
    np = pytest.importorskip("numpy")
    d = neon.Dictionary({"n": np.int64(3), "tol": np.float32(0.5), "list": [np.int32(1), np.float64(2.5)]})
    assert d.entryType("n") == "int"
    assert d.get_int("n") == 3
    assert d.entryType("tol") == "double"
    assert d.get_double("tol") == 0.5
    tokens = d.get_token_list("list")
    assert [tokens.type_name(i) for i in range(tokens.size())] == ["int", "double"]


def test_dictionary_rejects_a_value_that_contains_itself():
    d = {}
    d["self"] = d
    with pytest.raises(ValueError, match="key 'self' contains itself"):
        neon.Dictionary(d)
    lst = [1]
    lst.append(lst)
    with pytest.raises(ValueError, match="key 'l' contains itself"):
        neon.Dictionary({"l": lst})
    # the same object twice side by side is fine
    shared = {"a": 1}
    assert neon.Dictionary({"x": shared, "y": shared}).subDict("y").get_int("a") == 1


@pytest.mark.parametrize("container", ["dict", "list"])
def test_dictionary_rejects_too_deep_nesting(container):
    value = 1.0
    for _ in range(100000):
        value = {"a": value} if container == "dict" else [value]
    with pytest.raises(RecursionError, match="key 'a' is nested deeper than 100 levels"):
        neon.Dictionary({"a": value})
    # a moderately nested value still converts
    nested = {"x": 1}
    for _ in range(90):
        nested = {"a": nested}
    assert neon.Dictionary(nested).subDict("a").isDict("a")

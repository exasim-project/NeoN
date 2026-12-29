// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>

#include <algorithm>
#include <any>
#include <string>
#include <typeinfo>
#include <vector>

#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/core/demangle.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/input.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

namespace
{

/* @brief The Python-facing name of the type a Dictionary entry or a token holds */
std::string typeName(const std::any& value)
{
    const auto& type = value.type();
    if (type == typeid(int)) return "int";
    if (type == typeid(double)) return "double";
    if (type == typeid(std::string)) return "string";
    if (type == typeid(bool)) return "bool";
    if (type == typeid(NeoN::Vec3)) return "Vec3";
    if (type == typeid(NeoN::TokenList)) return "TokenList";
    if (type == typeid(NeoN::Dictionary)) return "Dictionary";
    return NeoN::demangle(type.name());
}

const std::any& entry(const NeoN::Dictionary& dict, const std::string& key)
{
    const auto it = dict.getMap().find(key);
    if (it == dict.getMap().end())
    {
        throw nb::key_error(("Key '" + key + "' not found in Dictionary").c_str());
    }
    return it->second;
}

std::any& token(NeoN::TokenList& tokens, sizeType idx)
{
    if (idx >= tokens.size())
    {
        throw nb::index_error(("Index " + std::to_string(idx)
                               + " out of range for a TokenList of size "
                               + std::to_string(tokens.size()))
                                  .c_str());
    }
    return tokens.tokens()[idx];
}

/* @brief The entry for key as T; a KeyError or TypeError, and nothing on stderr, otherwise */
template<typename T>
T getEntry(NeoN::Dictionary& dict, const std::string& key, const std::string& name)
{
    const std::any& value = entry(dict, key);
    if (!dict.isType<T>(key))
    {
        throw nb::type_error(
            ("Value for key '" + key + "' is a " + typeName(value) + ", not a " + name).c_str()
        );
    }
    return dict.get<T>(key);
}

/* @brief The token at idx as T; an IndexError or TypeError, and nothing on stderr, otherwise */
template<typename T>
T getToken(NeoN::TokenList& tokens, sizeType idx, const std::string& name)
{
    const std::any& value = token(tokens, idx);
    if (!tokens.isType<T>(idx))
    {
        throw nb::type_error(("Token " + std::to_string(idx) + " is a " + typeName(value)
                              + ", not a " + name)
                                 .c_str());
    }
    return tokens.get<T>(idx);
}

/* @brief d.get: d.get[T] gives the typed getter for T */
struct DictionaryGetProxy
{
    nb::object dict;
};

/* @brief d.get[T]: called with a key */
struct DictionaryTypedGet
{
    nb::object dict;
    nb::object type;
};

/* @brief d.getOrDefault: d.getOrDefault[T] gives the typed getter for T with a default */
struct DictionaryGetOrDefaultProxy
{
    nb::object dict;
};

/* @brief d.getOrDefault[T]: called with a key and the default for a missing key */
struct DictionaryTypedGetOrDefault
{
    DictionaryTypedGet get;
};

/* @brief A Switch word (yes/no, on/off, true/false) as bool */
bool parseSwitch(const std::string& word, bool& out)
{
    for (const char* t : {"true", "on", "yes", "y", "t"})
    {
        if (word == t)
        {
            out = true;
            return true;
        }
    }
    for (const char* f : {"false", "off", "no", "n", "f", "none"})
    {
        if (word == f)
        {
            out = false;
            return true;
        }
    }
    return false;
}

// The dicts and lists being converted, innermost last: a value that is one of them contains
// itself, e.g. d["self"] = d, and would recurse without end.
using OpenContainers = std::vector<PyObject*>;

// Nesting depth of dicts and lists beyond which the conversion raises RecursionError. A fixed
// bound rather than Py_EnterRecursiveCall: Python's C recursion limit (8000 levels in 3.12) is
// deeper than the native stack holds for this recursion, and sys.setrecursionlimit can raise it.
constexpr std::size_t maxNesting = 100;

// isinstance(value, numbers.<abc>): also true for the NumPy scalars, e.g. np.int64, np.float32
bool isNumber(nb::handle value, const char* abc)
{
    return nb::isinstance(value, nb::module_::import_("numbers").attr(abc));
}

NeoN::Dictionary toDictionary(const nb::dict& values, OpenContainers& open);

/* @brief A Python value as the C++ type insert_* stores; key names it in the error message */
std::any toAny(nb::handle value, const std::string& key, OpenContainers& open)
{
    // bool before int: True is also an int in Python
    if (nb::isinstance<nb::bool_>(value)) return nb::cast<bool>(value);
    if (nb::isinstance<nb::str>(value)) return nb::cast<std::string>(value);
    if (nb::isinstance<NeoN::Vec3>(value)) return nb::cast<NeoN::Vec3>(value);
    if (nb::isinstance<NeoN::TokenList>(value)) return nb::cast<NeoN::TokenList>(value);
    if (nb::isinstance<NeoN::Dictionary>(value)) return nb::cast<NeoN::Dictionary>(value);
    if (nb::isinstance<nb::dict>(value) || nb::isinstance<nb::list>(value))
    {
        if (std::find(open.begin(), open.end(), value.ptr()) != open.end())
        {
            throw nb::value_error(("Value for key '" + key + "' contains itself").c_str());
        }
        if (open.size() >= maxNesting)
        {
            const auto message = "Value for key '" + key + "' is nested deeper than "
                               + std::to_string(maxNesting) + " levels";
            PyErr_SetString(PyExc_RecursionError, message.c_str());
            throw nb::python_error();
        }
        open.push_back(value.ptr());
        std::any result;
        if (nb::isinstance<nb::dict>(value))
        {
            result = toDictionary(nb::borrow<nb::dict>(value), open);
        }
        else
        {
            NeoN::TokenList tokens;
            for (nb::handle token : nb::borrow<nb::list>(value))
            {
                tokens.insert(toAny(token, key, open));
            }
            result = std::move(tokens);
        }
        open.pop_back();
        return result;
    }
    if (nb::isinstance<nb::int_>(value) || isNumber(value, "Integral"))
    {
        int i = 0;
        if (nb::try_cast(value, i)) return i;
        throw nb::type_error(("Value for key '" + key + "' does not fit into an int").c_str());
    }
    if (nb::isinstance<nb::float_>(value) || isNumber(value, "Real"))
    {
        return PyFloat_AsDouble(value.ptr());
    }
    throw nb::type_error(("Value for key '" + key + "' has the unsupported type "
                          + nb::cast<std::string>(nb::str(value.type())))
                             .c_str());
}

NeoN::Dictionary toDictionary(const nb::dict& values, OpenContainers& open)
{
    NeoN::Dictionary dict;
    for (auto [key, value] : values)
    {
        if (!nb::isinstance<nb::str>(key))
        {
            throw nb::type_error(
                ("Dictionary keys must be str, not " + nb::cast<std::string>(nb::repr(key))).c_str()
            );
        }
        const auto name = nb::cast<std::string>(key);
        dict.insert(name, toAny(value, name, open));
    }
    return dict;
}

NeoN::Dictionary toDictionary(const nb::dict& values)
{
    OpenContainers open {values.ptr()};
    return toDictionary(values, open);
}

bool isBuiltin(nb::handle type, PyTypeObject* builtin)
{
    return type.ptr() == reinterpret_cast<PyObject*>(builtin);
}

/* @brief Whether type is list[str] */
bool isStrList(nb::handle type)
{
    if (!nb::hasattr(type, "__origin__") || !nb::hasattr(type, "__args__")) return false;
    nb::tuple args = nb::cast<nb::tuple>(type.attr("__args__"));
    return isBuiltin(type.attr("__origin__"), &PyList_Type) && args.size() == 1
        && isBuiltin(args[0], &PyUnicode_Type);
}

/* @brief The entry for key as the Python type get.type, dispatched on the stored type */
nb::object typedGet(const DictionaryTypedGet& get, const std::string& key)
{
    auto& dict = nb::cast<NeoN::Dictionary&>(get.dict);
    const std::any& value = entry(dict, key);
    const nb::handle type = get.type;
    const std::string requested = nb::cast<std::string>(nb::str(type));
    auto wrongType = [&]()
    {
        return nb::type_error(
            ("Value for key '" + key + "' is a " + typeName(value) + ", not " + requested).c_str()
        );
    };

    if (isBuiltin(type, &PyBool_Type))
    {
        if (const auto* b = std::any_cast<bool>(&value)) return nb::bool_(*b);
        bool parsed = false;
        if (const auto* s = std::any_cast<std::string>(&value); s && parseSwitch(*s, parsed))
        {
            return nb::bool_(parsed);
        }
        throw wrongType();
    }
    if (isBuiltin(type, &PyLong_Type))
    {
        if (const auto* i = std::any_cast<int>(&value)) return nb::int_(*i);
        throw wrongType();
    }
    if (isBuiltin(type, &PyFloat_Type))
    {
        if (const auto* d = std::any_cast<double>(&value)) return nb::float_(*d);
        if (const auto* i = std::any_cast<int>(&value)) return nb::float_(*i);
        throw wrongType();
    }
    if (isBuiltin(type, &PyUnicode_Type))
    {
        if (const auto* s = std::any_cast<std::string>(&value)) return nb::cast(*s);
        throw wrongType();
    }
    if (type.is(nb::type<NeoN::Vec3>()))
    {
        if (const auto* v = std::any_cast<NeoN::Vec3>(&value)) return nb::cast(*v);
        throw wrongType();
    }
    if (type.is(nb::type<NeoN::TokenList>()))
    {
        if (const auto* t = std::any_cast<NeoN::TokenList>(&value)) return nb::cast(*t);
        throw wrongType();
    }
    if (type.is(nb::type<NeoN::Dictionary>()))
    {
        if (dict.isDict(key))
        {
            return nb::cast(&dict.subDict(key), nb::rv_policy::reference_internal, get.dict);
        }
        throw wrongType();
    }
    if (isStrList(type))
    {
        if (auto* tokens = std::any_cast<NeoN::TokenList>(&dict[key]))
        {
            nb::list out;
            for (sizeType i = 0; i < tokens->size(); ++i)
            {
                if (!tokens->isType<std::string>(i)) throw wrongType();
                out.append(nb::cast(tokens->get<std::string>(i)));
            }
            return out;
        }
        throw wrongType();
    }
    throw nb::type_error(("Dictionary.get does not support type " + requested).c_str());
}

}

void registerInputs(nb::module_& m)
{
    nb::class_<DictionaryTypedGet>(m, "DictionaryTypedGet", "d.get[T]: call with a key")
        .def(
            "__call__",
            [](const DictionaryTypedGet& self, const std::string& key)
            { return typedGet(self, key); },
            "key"_a,
            "The value for key as T; KeyError if missing, TypeError if not a T"
        );

    nb::class_<DictionaryTypedGetOrDefault>(
        m, "DictionaryTypedGetOrDefault", "d.getOrDefault[T]: call with a key and a default"
    )
        .def(
            "__call__",
            [](const DictionaryTypedGetOrDefault& self,
               const std::string& key,
               nb::object defaultValue)
            {
                if (!nb::cast<NeoN::Dictionary&>(self.get.dict).contains(key)) return defaultValue;
                return typedGet(self.get, key);
            },
            "key"_a,
            "default_value"_a.none(),
            "The value for key as T, or default_value if key is missing; TypeError if not a T"
        );

    nb::class_<DictionaryGetProxy>(m, "DictionaryGetProxy", "d.get: index with a type, d.get[int]")
        .def(
            "__getitem__",
            [](const DictionaryGetProxy& self, nb::object type) {
                return DictionaryTypedGet {self.dict, type};
            },
            "type"_a,
            "The typed getter for int, float, str, bool, Vec3, TokenList, Dictionary or list[str]"
        );

    nb::class_<DictionaryGetOrDefaultProxy>(
        m, "DictionaryGetOrDefaultProxy", "d.getOrDefault: index with a type, d.getOrDefault[int]"
    )
        .def(
            "__getitem__",
            [](const DictionaryGetOrDefaultProxy& self, nb::object type) {
                return DictionaryTypedGetOrDefault {{self.dict, type}};
            },
            "type"_a,
            "The typed getter with a default, for the types d.get[T] reads"
        );


    // TokenList bindings - simplified version without std::any direct access
    nb::class_<NeoN::TokenList>(m, "TokenList", "A list of tokens storing values of any type")
        .def(nb::init<>(), "Create an empty TokenList")
        .def(nb::init<const NeoN::TokenList&>(), "Copy constructor")
        .def(
            "__init__",
            [](NeoN::TokenList& self, const std::vector<std::string>& strings)
            {
                new (&self) NeoN::TokenList();
                for (const auto& s : strings)
                {
                    self.insert(std::any(s));
                }
            },
            "strings"_a,
            "Create a TokenList from a Python list of strings (e.g. TokenList(['linear']))"
        )
        .def("empty", &NeoN::TokenList::empty, "Check if the token list is empty")
        .def("size", &NeoN::TokenList::size, "Get the size of the token list")
        .def("remove", &NeoN::TokenList::remove, "index"_a, "Remove value at specified index")
        // Add typed get methods for common types
        .def(
            "get_int",
            [](NeoN::TokenList& self, sizeType idx) -> int
            { return getToken<int>(self, idx, "int"); },
            "idx"_a,
            "Get int value at index"
        )
        .def(
            "get_double",
            [](NeoN::TokenList& self, sizeType idx) -> double
            { return getToken<double>(self, idx, "double"); },
            "idx"_a,
            "Get double value at index"
        )
        .def(
            "get_string",
            [](NeoN::TokenList& self, sizeType idx) -> std::string
            { return getToken<std::string>(self, idx, "string"); },
            "idx"_a,
            "Get string value at index"
        )
        .def(
            "get_bool",
            [](NeoN::TokenList& self, sizeType idx) -> bool
            { return getToken<bool>(self, idx, "bool"); },
            "idx"_a,
            "Get bool value at index"
        )
        .def(
            "type_name",
            [](NeoN::TokenList& self, sizeType idx) { return typeName(token(self, idx)); },
            "idx"_a,
            "The type of the token at index: 'int', 'double', 'string', 'bool', 'Vec3', "
            "'TokenList' or 'Dictionary' (else the C++ type)"
        )
        // Add typed insert methods
        .def(
            "insert_int",
            [](NeoN::TokenList& self, int value) { self.insert(std::any(value)); },
            "value"_a,
            "Insert int value"
        )
        .def(
            "insert_double",
            [](NeoN::TokenList& self, double value) { self.insert(std::any(value)); },
            "value"_a,
            "Insert double value"
        )
        .def(
            "insert_string",
            [](NeoN::TokenList& self, const std::string& value) { self.insert(std::any(value)); },
            "value"_a,
            "Insert string value"
        )
        .def(
            "insert_bool",
            [](NeoN::TokenList& self, bool value) { self.insert(std::any(value)); },
            "value"_a,
            "Insert bool value"
        )
        .def(
            "__repr__",
            [](const NeoN::TokenList& self)
            { return "<TokenList size=" + std::to_string(self.size()) + ">"; }
        );

    // Dictionary bindings - using the correct interface
    nb::class_<NeoN::Dictionary>(m, "Dictionary", "A dictionary storing key-value pairs")
        .def(nb::init<>(), "Create an empty Dictionary")
        .def(nb::init<const NeoN::Dictionary&>(), "Copy constructor")
        .def(
            "__init__",
            [](NeoN::Dictionary& self, const nb::dict& values)
            { new (&self) NeoN::Dictionary(toDictionary(values)); },
            "values"_a,
            "Create a Dictionary from a Python dict, also a nested one. A value is a bool, int, "
            "float, str, Vec3, TokenList, Dictionary, dict or list (which becomes a TokenList)"
        )
        .def("empty", &NeoN::Dictionary::empty, "Check if the dictionary is empty")
        .def(
            "size",
            [](const NeoN::Dictionary& self) { return self.keys().size(); },
            "Get number of keys in dictionary"
        )
        .def("contains", &NeoN::Dictionary::contains, "key"_a, "Check if key exists in dictionary")
        .def("remove", &NeoN::Dictionary::remove, "key"_a, "Remove entry with specified key")
        .def("keys", &NeoN::Dictionary::keys, "Get all keys in the dictionary")
        .def_prop_ro(
            "get",
            [](nb::object self) { return DictionaryGetProxy {self}; },
            "Typed reads: d.get[int](\"n\") raises KeyError if n is missing"
        )
        .def_prop_ro(
            "getOrDefault",
            [](nb::object self) { return DictionaryGetOrDefaultProxy {self}; },
            "Typed reads with a default: d.getOrDefault[int](\"n\", 1) is 1 if n is missing"
        )
        .def(
            "isDict",
            &NeoN::Dictionary::isDict,
            "key"_a,
            "Check if the value for key is a sub-dictionary"
        )
        .def(
            "entryType",
            [](const NeoN::Dictionary& self, const std::string& key)
            { return typeName(entry(self, key)); },
            "key"_a,
            "The type of the value for key: 'int', 'double', 'string', 'bool', 'Vec3', "
            "'TokenList' or 'Dictionary' (else the C++ type)"
        )
        // Add typed get methods for common types
        .def(
            "get_int",
            [](NeoN::Dictionary& self, const std::string& key) -> int
            { return getEntry<int>(self, key, "int"); },
            "key"_a,
            "Get int value for key"
        )
        .def(
            "get_double",
            [](NeoN::Dictionary& self, const std::string& key) -> double
            { return getEntry<double>(self, key, "double"); },
            "key"_a,
            "Get double value for key"
        )
        .def(
            "get_vec3",
            [](NeoN::Dictionary& self, const std::string& key) -> NeoN::Vec3
            { return getEntry<NeoN::Vec3>(self, key, "Vec3"); },
            "key"_a,
            "Get Vec3 value for key"
        )
        .def(
            "get_string",
            [](NeoN::Dictionary& self, const std::string& key) -> std::string
            { return getEntry<std::string>(self, key, "string"); },
            "key"_a,
            "Get string value for key"
        )
        .def(
            "get_bool",
            [](NeoN::Dictionary& self, const std::string& key) -> bool
            { return getEntry<bool>(self, key, "bool"); },
            "key"_a,
            "Get bool value for key"
        )
        // Add typed insert methods
        .def(
            "insert_int",
            [](NeoN::Dictionary& self, const std::string& key, int value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert int value"
        )
        .def(
            "insert_double",
            [](NeoN::Dictionary& self, const std::string& key, double value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert double value"
        )
        .def(
            "insert_vec3",
            [](NeoN::Dictionary& self, const std::string& key, const NeoN::Vec3& value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert Vec3 value, e.g. the fixedValue of a vector boundary condition"
        )
        .def(
            "insert_string",
            [](NeoN::Dictionary& self, const std::string& key, const std::string& value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert string value"
        )
        .def(
            "insert_bool",
            [](NeoN::Dictionary& self, const std::string& key, bool value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert bool value"
        )
        .def(
            "insert_token_list",
            [](NeoN::Dictionary& self, const std::string& key, const NeoN::TokenList& value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert a TokenList value (e.g. a discretisation scheme)"
        )
        .def(
            "get_token_list",
            [](NeoN::Dictionary& self, const std::string& key) -> NeoN::TokenList
            { return getEntry<NeoN::TokenList>(self, key, "TokenList"); },
            "key"_a,
            "Get TokenList value for key (e.g. a discretisation scheme)"
        )
        .def(
            "__repr__",
            [](const NeoN::Dictionary& self)
            { return "<Dictionary size=" + std::to_string(self.keys().size()) + ">"; }
        )
        .def(
            "__contains__",
            [](const NeoN::Dictionary& self, const std::string& key) { return self.contains(key); },
            "key"_a
        )
        .def(
            "subDict",
            [](NeoN::Dictionary& self, const std::string& key) -> NeoN::Dictionary&
            {
                if (!self.contains(key))
                    throw nb::key_error(("Key '" + key + "' not found in Dictionary").c_str());
                if (!self.isDict(key))
                    throw nb::type_error(
                        ("Value for key '" + key + "' is not a sub-dictionary").c_str()
                    );
                return self.subDict(key);
            },
            "key"_a,
            nb::rv_policy::reference_internal
        )
        .def(
            "insert_dict",
            [](NeoN::Dictionary& self, const std::string& key, const NeoN::Dictionary& value)
            { self.insert(key, std::any(value)); },
            "key"_a,
            "value"_a,
            "Insert a sub-dictionary value"
        );
}

} // namespace NeoN::bindings

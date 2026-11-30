// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <numeric>
#include <ranges>
#include <iostream> // for operator<<, basic_ostream, endl, cerr, ostream
#include <any>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <algorithm>
#include <vector>

#include "NeoN/core/dictionary.hpp"

namespace NeoN
{

/* @brief basic function to convert std::any to std::string
 *
 * The function tries to convert a given std::any to either an
 * int, float, or Dictionary. In case of a dictionary toString is
 * applied recursively
 *
 * @return the resulting string
 */
std::string toString(std::any& in)
{
    try
    {
        return std::to_string(std::any_cast<int>(in));
    }
    catch (const std::bad_any_cast& e)
    {}
    try
    {
        return std::any_cast<std::string>(in);
    }
    catch (const std::bad_any_cast& e)
    {}
    try
    {
        return std::to_string(std::any_cast<float>(in));
    }
    catch (const std::bad_any_cast& e)
    {}
    try
    {
        auto d = std::any_cast<Dictionary>(in);
        std::string ret = "{\n";
        for (auto [k, v] : d.getMap())
        {
            ret += k + ": ";
            ret += toString(v);
            ret += "\n";
        }
        ret += "}";
        return ret;
    }
    catch (const std::bad_any_cast& e)
    {}

    return "???";
}

void logOutRange(
    const std::out_of_range& e,
    const std::string& key,
    const std::unordered_map<std::string, std::any>& data
)
{
    // TODO use NeoN error here
    std::cerr << "Key not found: " << key << " \n"
              << "available keys are: \n"
              << std::accumulate(
                     data.begin(),
                     data.end(),
                     std::string(""),
                     [](const std::string& a, const std::pair<std::string, std::any>& b)
                     { return a + "  - " + b.first + " \n"; }
                 )
              << e.what() << std::endl;
}

Dictionary::Dictionary(const std::unordered_map<std::string, std::any>& keyValuePairs)
    : data_(keyValuePairs)
{
    auto k = data_ | std::views::keys;
    keyOrder_.assign(k.begin(), k.end());
}

Dictionary::Dictionary(const std::initializer_list<std::pair<std::string, std::any>>& initList)
{
    for (const auto& pair : initList)
    {
        if (data_.insert(pair).second)
        {
            keyOrder_.push_back(pair.first);
        }
    }
}

void Dictionary::insert(const std::string& key, const std::any& value)
{
    if (!contains(key))
    {
        std::erase(keyOrder_, key); // a key removed through getMap()
        keyOrder_.push_back(key);
    }
    data_[key] = value;
}

void Dictionary::insert(const std::string& key, std::any&& value)
{
    if (!contains(key))
    {
        std::erase(keyOrder_, key);
        keyOrder_.push_back(key);
    }
    data_[key] = std::move(value);
}

void Dictionary::remove(const std::string& key)
{
    data_.erase(key);
    std::erase(keyOrder_, key);
}

bool Dictionary::contains(const std::string& key) const { return data_.contains(key); }

std::any& Dictionary::operator[](const std::string& key)
{
    try
    {
        return data_.at(key);
    }
    catch (const std::out_of_range& e)
    {
        logOutRange(e, key, data_);
        throw e;
    }
}

const std::any& Dictionary::operator[](const std::string& key) const
{
    try
    {
        return data_.at(key);
    }
    catch (const std::out_of_range& e)
    {
        logOutRange(e, key, data_);
        throw e;
    }
}

Dictionary& Dictionary::subDict(const std::string& key)
{
    return std::any_cast<Dictionary&>(operator[](key));
}

const Dictionary& Dictionary::subDict(const std::string& key) const
{
    return std::any_cast<const Dictionary&>(operator[](key));
}

bool Dictionary::isDict(const std::string& key) const { return isType<Dictionary>(key); }

// get keys of the dictionary in insertion order; keys added through getMap() come last
std::vector<std::string> Dictionary::keys() const
{
    std::vector<std::string> ret;
    ret.reserve(data_.size());
    for (const auto& key : keyOrder_)
    {
        if (data_.contains(key))
        {
            ret.push_back(key);
        }
    }
    if (ret.size() != data_.size())
    {
        for (const auto& key : data_ | std::views::keys)
        {
            if (std::ranges::find(ret, key) == ret.end())
            {
                ret.push_back(key);
            }
        }
    }
    return ret;
}

std::unordered_map<std::string, std::any>& Dictionary::getMap() { return data_; }

const std::unordered_map<std::string, std::any>& Dictionary::getMap() const { return data_; }

std::ostream& operator<<(std::ostream& os, const Dictionary& in)
{
    os << "{\n";
    for (auto [k, v] : in.getMap())
    {
        os << k << ": " << toString(v) << " ";
        os << "\n";
    }
    os << "}" << std::flush;
    return os;
}
} // namespace NeoN

// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/core/dictionary.hpp"

TEST_CASE("Dictionary operations", "[dictionary]")
{
    NeoN::Dictionary dict;

    SECTION("Insert and retrieve values")
    {
        dict.insert("key1", 42);
        dict.insert("key2", std::string("Hello"));

        REQUIRE(std::any_cast<int>(dict["key1"]) == 42);
        REQUIRE(dict.get<int>("key1") == 42);
        REQUIRE(std::any_cast<std::string>(dict["key2"]) == "Hello");
        REQUIRE(dict.get<std::string>("key2") == "Hello");
    }

    SECTION("check values")
    {
        dict.insert("key", 42);
        dict["key"] = 43;

        REQUIRE(dict.contains("key"));
        REQUIRE(!dict.isDict("key"));
    }

    SECTION("Modify values")
    {
        dict.insert("key", 42);
        dict["key"] = 43;

        REQUIRE(dict.get<int>("key") == 43);
    }

    SECTION("remove values")
    {
        dict.insert("key", 42);
        dict["key"] = 43;
        dict.remove("key");

        REQUIRE(!dict.contains("key"));
    }

    SECTION("Access non-existent key")
    {
        REQUIRE_THROWS_AS(dict["non_existent_key"], std::out_of_range);
        REQUIRE_THROWS_AS(dict.get<int>("non_existent_key"), std::out_of_range);
    }

    SECTION("subDict")
    {
        NeoN::Dictionary subDict;
        subDict.insert("key1", 42);
        subDict.insert("key2", std::string("Hello"));

        dict.insert("subDict", subDict);

        NeoN::Dictionary& sDict = dict.subDict("subDict");
        REQUIRE(sDict.get<int>("key1") == 42);
        REQUIRE(sDict.get<std::string>("key2") == "Hello");

        sDict.get<int>("key1") = 100;

        // check if the value is modified
        REQUIRE(dict.isDict("subDict"));
        NeoN::Dictionary& sDict2 = dict.subDict("subDict");
        REQUIRE(sDict2.get<int>("key1") == 100);
    }

    SECTION("initialize with map")
    {
        NeoN::Dictionary dictInit({{"key1", 42}, {"key2", std::string("Hello")}});

        REQUIRE(dictInit.get<int>("key1") == 42);
        REQUIRE(dictInit.get<std::string>("key2") == "Hello");
    }

    SECTION("keys in insertion order")
    {
        dict.insert("zeta", 1);
        dict.insert("alpha", 2);
        dict.insert("mu", 3);
        dict.insert("zeta", 4); // overwriting keeps the position
        REQUIRE(dict.keys() == std::vector<std::string> {"zeta", "alpha", "mu"});

        dict.remove("alpha");
        dict.insert("alpha", 5);
        REQUIRE(dict.keys() == std::vector<std::string> {"zeta", "mu", "alpha"});

        NeoN::Dictionary copy(dict);
        REQUIRE(copy.keys() == dict.keys());
    }

    SECTION("remove by a key the map owns")
    {
        dict.insert("b", 1);
        dict.insert("a", 2);
        // the argument refers to the key stored in the map, which erasing the entry destroys
        const std::string& stored = dict.getMap().find("b")->first;
        dict.remove(stored);
        REQUIRE(dict.keys() == std::vector<std::string> {"a"});
        REQUIRE(!dict.contains("b"));

        dict.remove("missing");
        REQUIRE(dict.keys() == std::vector<std::string> {"a"});
    }

    SECTION("isType")
    {
        dict.insert("key", 42);
        REQUIRE(dict.isType<int>("key"));
        REQUIRE(!dict.isType<double>("key"));
        REQUIRE(!dict.isType<int>("missing"));
    }
}

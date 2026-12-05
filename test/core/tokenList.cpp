// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

TEST_CASE("tokenList")
{
    NeoN::TokenList tokenList;
    REQUIRE(tokenList.empty());

    tokenList.insert(1);
    tokenList.insert(2.0);
    tokenList.insert(std::string("string"));

    REQUIRE(tokenList.size() == 3);

    SECTION("GetToken")
    {
        REQUIRE(tokenList.size() == 3);
        REQUIRE(tokenList.get<NeoN::label>(0) == 1);
        REQUIRE(tokenList.get<NeoN::scalar>(1) == 2.0);
        REQUIRE(tokenList.get<std::string>(2) == "string");
    }

    SECTION("RemoveToken")
    {
        tokenList.remove(1);
        REQUIRE(tokenList.size() == 2);
        REQUIRE(tokenList.get<NeoN::label>(0) == 1);
        REQUIRE(tokenList.get<std::string>(1) == "string");
    }

    SECTION("check bad any cast")
    {
        REQUIRE_THROWS_AS(tokenList.get<std::string>(0), std::bad_any_cast);
    }

    SECTION("PopToken")
    {
        REQUIRE(tokenList.size() == 3);
        auto firstToken = tokenList.popFront<NeoN::label>();
        auto secondToken = tokenList.popFront<NeoN::scalar>();
        auto thirdToken = tokenList.popFront<std::string>();
        REQUIRE(firstToken == 1);
        REQUIRE(secondToken == 2.0);
        REQUIRE(thirdToken == "string");
        REQUIRE(tokenList.size() == 0);
    }

    SECTION("Next Token")
    {
        auto tl = NeoN::TokenList({1, 2.0, std::string("string")});
        REQUIRE(tl.size() == 3);
        REQUIRE(tl.next<NeoN::label>() == 1);
        REQUIRE(tl.next<NeoN::scalar>() == 2.0);
        REQUIRE(tl.next<std::string>() == "string");
        REQUIRE_THROWS_AS(tl.next<NeoN::label>(), std::out_of_range);
    }

    SECTION("isType")
    {
        REQUIRE(tokenList.isType<NeoN::label>(0));
        REQUIRE(tokenList.isType<NeoN::scalar>(1));
        REQUIRE(tokenList.isType<std::string>(2));
        REQUIRE(!tokenList.isType<std::string>(0));
        REQUIRE(!tokenList.isType<NeoN::label>(3));
    }

    SECTION("Access out of bound index")
    {
        REQUIRE_THROWS_AS(tokenList.get<NeoN::label>(3), std::out_of_range);
    }
}

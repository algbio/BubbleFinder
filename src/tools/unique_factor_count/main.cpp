#include "unique_factor_count.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv)
{
    try
    {
        std::string input;
        for (int i = 1; i < argc; ++i)
        {
            const std::string option = argv[i];
            if (option == "--help")
            {
                std::cout << "bf_unique_factor_count --input factors.bfuc\n";
                return 0;
            }
            if (i + 1 == argc)
                throw std::runtime_error("option requires a value");
            const std::string value = argv[++i];
            if (option == "--input")
            {
                if (!input.empty())
                    throw std::runtime_error("duplicate --input");
                input = value;
            }
            else
                throw std::runtime_error("unknown option");
        }
        if (input.empty())
            throw std::runtime_error("--input is required");
        const auto data = bfuc::read_binary(input);
        const auto result = bfuc::count_exact(data);
        std::cout << bfuc::result_json(result);
        if (!std::cout)
            throw std::runtime_error("cannot write result");
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "bf_unique_factor_count: " << e.what() << '\n';
        return 2;
    }
}

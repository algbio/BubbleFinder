// Helpers to copy and swap the children of a nested tree without recursion.
#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace nested_tree
{

    template <class Trees, class Function> void visit(Trees &trees, Function function)
    {
        using Tree = typename Trees::value_type;
        std::vector<Tree *> stack;
        stack.reserve(trees.size());
        for (auto it = trees.rbegin(); it != trees.rend(); ++it)
            stack.push_back(&*it);
        while (!stack.empty())
        {
            Tree *tree = stack.back();
            stack.pop_back();
            function(*tree);
            for (auto it = tree->children.rbegin(); it != tree->children.rend(); ++it)
            {
                stack.push_back(&*it);
            }
        }
    }

    template <class Trees, class Mapper>
    void write(std::ostream &out, const Trees &trees, Mapper mapper)
    {
        using Tree = typename Trees::value_type;
        struct Visit
        {
            const Tree *tree;
            std::size_t depth;
        };
        struct Node
        {
            std::string entrance;
            std::string exit;
            bool children = false;
        };
        std::vector<Visit> pending;
        std::vector<Node> path;
        pending.reserve(trees.size());
        for (auto it = trees.rbegin(); it != trees.rend(); ++it)
            pending.push_back({&*it, 0});
        bool wrote = false;
        auto close = [&]()
        {
            Node node = std::move(path.back());
            path.pop_back();
            if (node.children)
                out.put(')');
            out << '<' << node.entrance << ',' << node.exit << '>';
        };
        while (!pending.empty())
        {
            const Visit current = pending.back();
            pending.pop_back();
            auto names = mapper(current.tree->entrance, current.tree->exit);
            const std::size_t child_depth = current.depth + (names ? 1 : 0);
            for (auto it = current.tree->children.rbegin(); it != current.tree->children.rend();
                 ++it)
            {
                pending.push_back({&*it, child_depth});
            }
            if (!names)
                continue;
            if (current.depth == path.size())
            {
                if (!path.empty())
                {
                    out.put('(');
                    path.back().children = true;
                }
            }
            else
            {
                while (path.size() > current.depth)
                    close();
                out.put(current.depth == 0 ? '\n' : ',');
            }
            path.push_back({std::move(names->first), std::move(names->second)});
            wrote = true;
        }
        while (!path.empty())
            close();
        if (wrote)
            out.put('\n');
    }

}

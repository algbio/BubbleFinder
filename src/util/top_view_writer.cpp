namespace spqr_partition_index::top_view
{
    namespace
    {

        constexpr std::uint64_t alignment = section_alignment;

        [[noreturn]] void fail(std::string_view detail)
        {
            throw std::runtime_error(std::string("invalid TOPVIEW section: ") +
                                     std::string(detail));
        }

        bool little_endian() noexcept
        {
            const std::uint16_t value = 1u;
            return *reinterpret_cast<const std::uint8_t *>(&value) == 1u;
        }

        std::uint64_t add(std::uint64_t left, std::uint64_t right, std::string_view detail)
        {
            if (left > invalid_u64 - right)
                fail(detail);
            return left + right;
        }

        std::uint64_t multiply(std::uint64_t left, std::uint64_t right, std::string_view detail)
        {
            if (left != 0u && right > invalid_u64 / left)
                fail(detail);
            return left * right;
        }

        std::uint64_t aligned(std::uint64_t value)
        {
            const std::uint64_t rest = value % alignment;
            return rest == 0u ? value : add(value, alignment - rest, "alignment");
        }

        std::uint64_t count(std::size_t value)
        {
            if (value > static_cast<std::size_t>(invalid_u64))
                fail("host count");
            return static_cast<std::uint64_t>(value);
        }

        std::size_t native_size(std::uint64_t value)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail("host address width");
            }
            return static_cast<std::size_t>(value);
        }

        std::size_t array_index(TopViewArray array)
        {
            const auto value = static_cast<std::size_t>(array);
            if (value >= top_view_array_count)
                fail("array id");
            return value;
        }

        std::uint64_t element_size(TopViewArray array)
        {
            switch (array)
            {
            case TopViewArray::atoms:
                return sizeof(AtomRecord);
            case TopViewArray::alias_offsets:
                return sizeof(std::uint64_t);
            case TopViewArray::alias_raws:
                return sizeof(std::uint64_t);
            case TopViewArray::pair_factors:
                return sizeof(PairFactorRecord);
            case TopViewArray::cliques:
                return sizeof(CliqueFactorRecord);
            case TopViewArray::clique_endpoints:
                return sizeof(std::uint32_t);
            case TopViewArray::clique_exceptions:
                return sizeof(CliqueExceptionRecord);
            case TopViewArray::oriented_relations:
                return sizeof(OrientedRelationRecord);
            case TopViewArray::oriented_rc_order:
                return sizeof(std::uint64_t);
            case TopViewArray::count:
                break;
            }
            fail("array element size");
        }

        std::uint64_t element_alignment(TopViewArray array)
        {
            switch (array)
            {
            case TopViewArray::atoms:
                return alignof(AtomRecord);
            case TopViewArray::alias_offsets:
                return alignof(std::uint64_t);
            case TopViewArray::alias_raws:
                return alignof(std::uint64_t);
            case TopViewArray::pair_factors:
                return alignof(PairFactorRecord);
            case TopViewArray::cliques:
                return alignof(CliqueFactorRecord);
            case TopViewArray::clique_endpoints:
                return alignof(std::uint32_t);
            case TopViewArray::clique_exceptions:
                return alignof(CliqueExceptionRecord);
            case TopViewArray::oriented_relations:
                return alignof(OrientedRelationRecord);
            case TopViewArray::oriented_rc_order:
                return alignof(std::uint64_t);
            case TopViewArray::count:
                break;
            }
            fail("array element alignment");
        }

        std::uint64_t atom_rank(const TopViewData &data, std::uint32_t atom)
        {
            if (atom >= data.atoms.size())
                fail("atom reference");
            return data.atoms[atom].canonical_name_rank;
        }

        template <class T> void write_vector(std::ostream &out, const std::vector<T> &values)
        {
            if (values.empty())
                return;
            const std::uint64_t bytes =
                multiply(count(values.size()), sizeof(T), "column byte size");
            if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
            {
                fail("column exceeds streamsize");
            }
            out.write(reinterpret_cast<const char *>(values.data()),
                      static_cast<std::streamsize>(bytes));
            if (!out)
                fail("column write");
        }

        void write_zeroes(std::ostream &out, std::uint64_t bytes)
        {
            static constexpr std::array<char, 8> zero{};
            while (bytes != 0u)
            {
                const auto chunk =
                    static_cast<std::size_t>(std::min<std::uint64_t>(bytes, zero.size()));
                out.write(zero.data(), static_cast<std::streamsize>(chunk));
                if (!out)
                    fail("padding write");
                bytes -= chunk;
            }
        }

        auto relation_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                atom_rank(data, relation.first_atom), relation.first_reverse,
                atom_rank(data, relation.second_atom), relation.second_reverse};
        }

        auto reverse_complement_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                atom_rank(data, relation.second_atom),
                static_cast<std::uint8_t>(1u - relation.second_reverse),
                atom_rank(data, relation.first_atom),
                static_cast<std::uint8_t>(1u - relation.first_reverse)};
        }

        auto relation_group_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            return std::min(relation_key(data, relation), reverse_complement_key(data, relation));
        }

        int compare_clique_endpoints(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right)
        {
            const std::uint64_t common =
                std::min<std::uint64_t>(left.endpoints_count, right.endpoints_count);
            for (std::uint64_t i = 0u; i != common; ++i)
            {
                const std::uint64_t l = atom_rank(
                    data, data.clique_endpoints.at(native_size(left.endpoints_begin + i)));
                const std::uint64_t r = atom_rank(
                    data, data.clique_endpoints.at(native_size(right.endpoints_begin + i)));
                if (l < r)
                    return -1;
                if (r < l)
                    return 1;
            }
            if (left.endpoints_count < right.endpoints_count)
                return -1;
            if (right.endpoints_count < left.endpoints_count)
                return 1;
            return 0;
        }

        void validate_relation(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            if (relation.first_atom >= data.atoms.size() ||
                relation.second_atom >= data.atoms.size() ||
                relation.first_atom == relation.second_atom || relation.first_reverse > 1u ||
                relation.second_reverse > 1u || relation.reserved != 0u ||
                (relation.flags & ~allowed_oriented_relation_flags) != 0u ||
                !valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
            {
                fail("oriented relation");
            }
            const bool ordered = (relation.flags & oriented_relation_ordered_flag) != 0u;
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (!ordered || (relation.topology_mask & predicate_superbubble) == 0u ||
                    (relation.topology_mask & predicate_ultrabubble) != 0u)
                {
                    fail("directed superbubble relation");
                }
            }
            else if (relation.kind == OrientedRelationKind::signed_ultrabubble)
            {
                if (ordered || (relation.topology_mask & predicate_ultrabubble) == 0u ||
                    (relation.topology_mask & predicate_snarl) == 0u ||
                    reverse_complement_key(data, relation) < relation_key(data, relation))
                {
                    fail("signed ultrabubble relation");
                }
            }
            else
            {
                fail("oriented relation kind");
            }
        }

    }

    bool fingerprint_is_nonzero(const std::array<std::uint8_t, 32> &fingerprint) noexcept
    {
        return std::any_of(fingerprint.begin(), fingerprint.end(),
                           [](std::uint8_t byte) { return byte != 0u; });
    }

    bool valid_topology_masks(std::uint8_t topology_mask, std::uint8_t nontrivial_mask) noexcept
    {
        return topology_mask != 0u &&
               (topology_mask & static_cast<std::uint8_t>(~known_predicates)) == 0u &&
               (nontrivial_mask & static_cast<std::uint8_t>(~topology_mask)) == 0u &&
               (((topology_mask & predicate_ultrabubble) == 0u) ||
                ((topology_mask & predicate_snarl) != 0u)) &&
               (((nontrivial_mask & predicate_ultrabubble) == 0u) ||
                ((nontrivial_mask & predicate_snarl) != 0u));
    }

    bool atom_semantic_less(const AtomRecord &left, const AtomRecord &right) noexcept
    {
        return left.canonical_name_rank < right.canonical_name_rank;
    }

    bool pair_factor_semantic_less(const TopViewData &data, const PairFactorRecord &left,
                                   const PairFactorRecord &right)
    {
        return std::pair<std::uint64_t, std::uint64_t>{atom_rank(data, left.first_atom),
                                                       atom_rank(data, left.second_atom)} <
               std::pair<std::uint64_t, std::uint64_t>{atom_rank(data, right.first_atom),
                                                       atom_rank(data, right.second_atom)};
    }

    bool same_pair_factor_key(const TopViewData &data, const PairFactorRecord &left,
                              const PairFactorRecord &right)
    {
        return !pair_factor_semantic_less(data, left, right) &&
               !pair_factor_semantic_less(data, right, left);
    }

    bool clique_factor_semantic_less(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right)
    {
        return compare_clique_endpoints(data, left, right) < 0;
    }

    bool same_clique_factor_key(const TopViewData &data, const CliqueFactorRecord &left,
                                const CliqueFactorRecord &right)
    {
        return compare_clique_endpoints(data, left, right) == 0;
    }

    bool oriented_relation_semantic_less(const TopViewData &data,
                                         const OrientedRelationRecord &left,
                                         const OrientedRelationRecord &right)
    {
        return relation_key(data, left) < relation_key(data, right);
    }

    bool same_oriented_relation_key(const TopViewData &data, const OrientedRelationRecord &left,
                                    const OrientedRelationRecord &right)
    {
        return relation_key(data, left) == relation_key(data, right);
    }

    bool oriented_relation_group_less(const TopViewData &data, const OrientedRelationRecord &left,
                                      const OrientedRelationRecord &right)
    {
        return relation_group_key(data, left) < relation_group_key(data, right);
    }

    void validate_top_view_data(const TopViewData &data)
    {
        if (!little_endian())
            fail("big-endian host");
        if (data.shard_index == invalid_u64 || data.shard_size == 0u ||
            data.global_node_count == 0u || data.shard_node_count == 0u ||
            data.shard_node_count > data.global_node_count || data.canonical_name_count == 0u ||
            data.capabilities != required_capabilities ||
            !fingerprint_is_nonzero(data.node_namespace_fingerprint))
        {
            fail("header binding");
        }
        (void)add(data.global_pair_begin, count(data.pair_factors.size()), "global pair ordinal");
        (void)add(data.global_clique_begin, count(data.cliques.size()), "global clique ordinal");
        (void)add(data.global_relation_begin, count(data.oriented_relations.size()),
                  "global relation ordinal");

        if (data.alias_offsets.size() != data.atoms.size() + 1u || data.alias_offsets.empty() ||
            data.alias_offsets.front() != 0u || data.alias_offsets.back() != data.alias_raws.size())
        {
            fail("alias offsets");
        }
        for (std::size_t i = 0u; i != data.atoms.size(); ++i)
        {
            const AtomRecord &atom = data.atoms[i];
            if (atom.reserved != 0u || atom.canonical_name_rank >= data.canonical_name_count ||
                atom.representative_global_raw >= data.global_node_count ||
                (i != 0u && !atom_semantic_less(data.atoms[i - 1u], atom)))
            {
                fail("atom order or binding");
            }
            const std::uint64_t begin = data.alias_offsets[i];
            const std::uint64_t end = data.alias_offsets[i + 1u];
            if (begin >= end || end > data.alias_raws.size() ||
                data.alias_raws[native_size(begin)] != atom.representative_global_raw)
            {
                fail("atom alias range");
            }
            for (std::uint64_t j = begin; j != end; ++j)
            {
                const std::uint64_t raw = data.alias_raws[native_size(j)];
                if (raw >= data.global_node_count ||
                    (j != begin && data.alias_raws[native_size(j - 1u)] >= raw))
                {
                    fail("atom aliases");
                }
            }
        }

        for (std::size_t i = 0u; i != data.pair_factors.size(); ++i)
        {
            const PairFactorRecord &pair = data.pair_factors[i];
            if (pair.first_atom >= data.atoms.size() || pair.second_atom >= data.atoms.size() ||
                pair.first_atom >= pair.second_atom || pair.flags != 0u || pair.reserved != 0u ||
                !valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                (pair.topology_mask & predicate_two_sep) == 0u ||
                (i != 0u && !pair_factor_semantic_less(data, data.pair_factors[i - 1u], pair)))
            {
                fail("pair factors are not sorted/reduced");
            }
        }

        std::uint64_t endpoint_cursor = 0u;
        std::uint64_t exception_cursor = 0u;
        for (std::size_t i = 0u; i != data.cliques.size(); ++i)
        {
            const CliqueFactorRecord &clique = data.cliques[i];
            if (clique.endpoints_begin != endpoint_cursor ||
                clique.exceptions_begin != exception_cursor || clique.endpoints_count < 2u ||
                clique.flags != 0u || clique.reserved != 0u ||
                !valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & predicate_two_sep) == 0u)
            {
                fail("clique header");
            }
            endpoint_cursor = add(endpoint_cursor, clique.endpoints_count, "clique endpoint range");
            exception_cursor =
                add(exception_cursor, clique.exceptions_count, "clique exception range");
            if (endpoint_cursor > data.clique_endpoints.size() ||
                exception_cursor > data.clique_exceptions.size())
            {
                fail("clique range");
            }
            for (std::uint64_t j = 0u; j != clique.endpoints_count; ++j)
            {
                const std::uint32_t atom =
                    data.clique_endpoints[native_size(clique.endpoints_begin + j)];
                if (atom >= data.atoms.size() ||
                    (j != 0u &&
                     data.clique_endpoints[native_size(clique.endpoints_begin + j - 1u)] >= atom))
                {
                    fail("clique endpoint order");
                }
            }
            const CliqueExceptionRecord *previous = nullptr;
            for (std::uint64_t j = 0u; j != clique.exceptions_count; ++j)
            {
                const auto &exception =
                    data.clique_exceptions[native_size(clique.exceptions_begin + j)];
                const std::uint8_t effective = exception.topology_override == topology_mask_inherit
                                                   ? clique.topology_mask
                                                   : exception.topology_override;
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
                    (effective & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (previous != nullptr &&
                     std::pair{previous->first_index, previous->second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("clique exceptions");
                }
                previous = &exception;
            }
            if (i != 0u && !clique_factor_semantic_less(data, data.cliques[i - 1u], clique))
            {
                fail("cliques are not sorted/reduced");
            }
        }
        if (endpoint_cursor != data.clique_endpoints.size() ||
            exception_cursor != data.clique_exceptions.size())
        {
            fail("unowned clique columns");
        }

        for (std::size_t i = 0u; i != data.oriented_relations.size(); ++i)
        {
            validate_relation(data, data.oriented_relations[i]);
            if (i != 0u && !oriented_relation_semantic_less(data, data.oriented_relations[i - 1u],
                                                            data.oriented_relations[i]))
            {
                fail("oriented relations are not globally reduced/output ordered");
            }
        }
        if (data.oriented_rc_order.size() != data.oriented_relations.size())
        {
            fail("oriented RC permutation count");
        }
        bool group_has_directed = false;
        bool group_has_ultrabubble = false;
        for (std::size_t i = 0u; i != data.oriented_rc_order.size(); ++i)
        {
            const std::uint64_t index = data.oriented_rc_order[i];
            if (index >= data.oriented_relations.size())
            {
                fail("oriented RC permutation index");
            }
            const auto &relation = data.oriented_relations[native_size(index)];
            const auto group = relation_group_key(data, relation);
            if (i != 0u)
            {
                const std::uint64_t previous_index = data.oriented_rc_order[i - 1u];
                const auto previous_group =
                    relation_group_key(data, data.oriented_relations[native_size(previous_index)]);
                if (group < previous_group)
                {
                    fail("oriented RC groups are not sorted");
                }
                if (previous_group < group)
                {
                    group_has_directed = false;
                    group_has_ultrabubble = false;
                }
            }
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (group_has_directed)
                {
                    fail("oriented RC group has multiple directed relations");
                }
                group_has_directed = true;
            }
            else
            {
                if (group_has_ultrabubble)
                {
                    fail("oriented RC group has multiple ultrabubbles");
                }
                group_has_ultrabubble = true;
            }
        }
    }

    void write_top_view(std::ostream &out, const TopViewData &data)
    {
        validate_top_view_data(data);
        TopViewPreambleDisk preamble;
        preamble.magic = magic;
        preamble.version = format_version;
        preamble.header_offset = sizeof(TopViewPreambleDisk);

        TopViewHeaderDisk header;
        header.magic = magic;
        header.version = format_version;
        header.header_bytes = sizeof(TopViewHeaderDisk);
        header.shard_index = data.shard_index;
        header.shard_offset = data.shard_offset;
        header.shard_size = data.shard_size;
        header.capabilities = data.capabilities;
        header.semantic_version = semantic_version;
        header.predicate_schema_version = predicate_schema_version;
        header.global_node_count = data.global_node_count;
        header.shard_node_count = data.shard_node_count;
        header.canonical_name_count = data.canonical_name_count;
        header.atom_count = count(data.atoms.size());
        header.alias_raw_count = count(data.alias_raws.size());
        header.pair_factor_count = count(data.pair_factors.size());
        header.clique_count = count(data.cliques.size());
        header.clique_endpoint_count = count(data.clique_endpoints.size());
        header.clique_exception_count = count(data.clique_exceptions.size());
        header.oriented_relation_count = count(data.oriented_relations.size());
        header.oriented_rc_order_count = count(data.oriented_rc_order.size());
        header.global_pair_begin = data.global_pair_begin;
        header.global_clique_begin = data.global_clique_begin;
        header.global_relation_begin = data.global_relation_begin;
        header.node_namespace_fingerprint = data.node_namespace_fingerprint;

        const std::array<std::uint64_t, top_view_array_count> counts = {
            count(data.atoms.size()),
            count(data.alias_offsets.size()),
            count(data.alias_raws.size()),
            count(data.pair_factors.size()),
            count(data.cliques.size()),
            count(data.clique_endpoints.size()),
            count(data.clique_exceptions.size()),
            count(data.oriented_relations.size()),
            count(data.oriented_rc_order.size())};
        std::uint64_t cursor = aligned(sizeof(TopViewHeaderDisk));
        for (std::size_t i = 0u; i != top_view_array_count; ++i)
        {
            header.arrays[i] = {cursor, counts[i]};
            cursor = aligned(
                add(cursor,
                    multiply(counts[i], element_size(static_cast<TopViewArray>(i)), "array bytes"),
                    "array end"));
        }
        header.total_bytes = add(preamble.header_offset, cursor, "TOPVIEW total bytes");

        out.write(reinterpret_cast<const char *>(&preamble), sizeof(preamble));
        out.write(reinterpret_cast<const char *>(&header), sizeof(header));
        if (!out)
            fail("header write");
        write_zeroes(out, aligned(sizeof(header)) - sizeof(header));

        std::uint64_t written_from_header = aligned(sizeof(header));
        const auto write_column = [&](TopViewArray id, const auto &values)
        {
            const auto &ref = header.arrays[array_index(id)];
            if (written_from_header != ref.offset)
                fail("writer column offset");
            write_vector(out, values);
            written_from_header = add(written_from_header,
                                      multiply(ref.count, element_size(id), "writer column bytes"),
                                      "writer column end");
            const std::uint64_t next = aligned(written_from_header);
            write_zeroes(out, next - written_from_header);
            written_from_header = next;
        };
        write_column(TopViewArray::atoms, data.atoms);
        write_column(TopViewArray::alias_offsets, data.alias_offsets);
        write_column(TopViewArray::alias_raws, data.alias_raws);
        write_column(TopViewArray::pair_factors, data.pair_factors);
        write_column(TopViewArray::cliques, data.cliques);
        write_column(TopViewArray::clique_endpoints, data.clique_endpoints);
        write_column(TopViewArray::clique_exceptions, data.clique_exceptions);
        write_column(TopViewArray::oriented_relations, data.oriented_relations);
        write_column(TopViewArray::oriented_rc_order, data.oriented_rc_order);
        if (written_from_header != cursor)
            fail("writer total bytes");
    }

    TopViewHeaderDisk peek_header(ByteSpan section_bytes)
    {
        if (!little_endian() || section_bytes.data == nullptr ||
            section_bytes.size < sizeof(TopViewPreambleDisk))
        {
            fail("mapped preamble");
        }
        TopViewPreambleDisk preamble;
        std::memcpy(&preamble, section_bytes.data, sizeof(preamble));
        if (preamble.magic != magic || preamble.version != format_version ||
            preamble.header_offset < sizeof(preamble) ||
            preamble.header_offset % section_alignment != 0u ||
            add(preamble.header_offset, sizeof(TopViewHeaderDisk), "mapped header bounds") >
                section_bytes.size)
        {
            fail("mapped preamble");
        }
        TopViewHeaderDisk header;
        std::memcpy(&header, section_bytes.data + preamble.header_offset, sizeof(header));
        if (header.magic != magic || header.version != format_version ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_bytes.size ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            header.capabilities != required_capabilities || header.shard_index == invalid_u64 ||
            header.shard_size == 0u || header.global_node_count == 0u ||
            header.shard_node_count == 0u || header.shard_node_count > header.global_node_count ||
            header.canonical_name_count == 0u ||
            !fingerprint_is_nonzero(header.node_namespace_fingerprint))
        {
            fail("mapped header catalogue");
        }
        return header;
    }

    TopViewHeaderDisk MappedTopView::peek_header(const void *section_bytes,
                                                 std::uint64_t section_size)
    {
        return top_view::peek_header(
            {static_cast<const std::uint8_t *>(section_bytes), section_size});
    }

    MappedTopView MappedTopView::bind(ByteSpan section_bytes, const ExpectedBindings &expected)
    {
        if (expected.required_capability_mask != required_capabilities)
        {
            fail("unsupported expected capabilities");
        }
        return bind(section_bytes.data, section_bytes.size, expected.shard_index,
                    expected.shard_offset, expected.shard_size, expected.global_node_count,
                    expected.shard_node_count, expected.canonical_name_count,
                    expected.node_namespace_fingerprint);
    }

    MappedTopView
    MappedTopView::bind(const void *section_bytes, std::uint64_t section_size,
                        std::uint64_t expected_shard_index, std::uint64_t expected_shard_offset,
                        std::uint64_t expected_shard_size, std::uint64_t expected_global_node_count,
                        std::uint64_t expected_shard_node_count,
                        std::uint64_t expected_canonical_name_count,
                        const std::array<std::uint8_t, 32> &expected_namespace_fingerprint)
    {
        if (!little_endian() || section_bytes == nullptr ||
            section_size < sizeof(TopViewPreambleDisk))
        {
            fail("mapped preamble");
        }
        (void)top_view::peek_header(
            {static_cast<const std::uint8_t *>(section_bytes), section_size});
        TopViewPreambleDisk preamble;
        std::memcpy(&preamble, section_bytes, sizeof(preamble));
        if (preamble.magic != magic || preamble.version != format_version ||
            preamble.header_offset < sizeof(preamble) || preamble.header_offset % alignment != 0u ||
            add(preamble.header_offset, sizeof(TopViewHeaderDisk), "mapped header bounds") >
                section_size)
        {
            fail("mapped preamble");
        }
        MappedTopView result;
        result.section_bytes_ = static_cast<const std::uint8_t *>(section_bytes);
        result.section_size_ = section_size;
        result.header_bytes_ = result.section_bytes_ + preamble.header_offset;
        std::memcpy(&result.header_, result.header_bytes_, sizeof(result.header_));
        const auto &header = result.header_;
        if (header.magic != magic || header.version != format_version ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_size || header.shard_index != expected_shard_index ||
            header.shard_offset != expected_shard_offset ||
            header.shard_size != expected_shard_size ||
            header.global_node_count != expected_global_node_count ||
            header.shard_node_count != expected_shard_node_count ||
            header.canonical_name_count != expected_canonical_name_count ||
            header.capabilities != required_capabilities ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            !fingerprint_is_nonzero(expected_namespace_fingerprint) ||
            header.node_namespace_fingerprint != expected_namespace_fingerprint)
        {
            fail("mapped header binding");
        }
        const std::array<std::uint64_t, top_view_array_count> counts = {
            header.atom_count,
            add(header.atom_count, 1u, "alias offset count"),
            header.alias_raw_count,
            header.pair_factor_count,
            header.clique_count,
            header.clique_endpoint_count,
            header.clique_exception_count,
            header.oriented_relation_count,
            header.oriented_rc_order_count};
        std::uint64_t cursor = aligned(sizeof(TopViewHeaderDisk));
        const std::uint64_t bytes_after_header = section_size - preamble.header_offset;
        for (std::size_t i = 0u; i != top_view_array_count; ++i)
        {
            const auto &ref = header.arrays[i];
            if (ref.offset != cursor || ref.count != counts[i] || ref.offset % alignment != 0u)
            {
                fail("mapped array catalogue");
            }
            if (ref.count != 0u)
            {
                const auto address =
                    reinterpret_cast<std::uintptr_t>(result.header_bytes_ + ref.offset);
                if (address % element_alignment(static_cast<TopViewArray>(i)) != 0u)
                {
                    fail("mapped array pointer alignment");
                }
            }
            const std::uint64_t end =
                add(ref.offset,
                    multiply(ref.count, element_size(static_cast<TopViewArray>(i)),
                             "mapped array bytes"),
                    "mapped array end");
            if (end > bytes_after_header)
                fail("mapped array bounds");
            cursor = aligned(end);
        }
        if (add(preamble.header_offset, cursor, "mapped total") != section_size ||
            add(header.global_pair_begin, header.pair_factor_count, "mapped pair ordinal") <
                header.global_pair_begin ||
            add(header.global_clique_begin, header.clique_count, "mapped clique ordinal") <
                header.global_clique_begin ||
            add(header.global_relation_begin, header.oriented_relation_count,
                "mapped relation ordinal") < header.global_relation_begin)
        {
            fail("mapped totals");
        }
        result.valid_ = true;
        result.validate_full();
        return result;
    }

    const TopViewHeaderDisk &MappedTopView::header() const
    {
        if (!valid_)
            throw std::runtime_error("TOPVIEW is not bound");
        return header_;
    }

#define BF_TOPVIEW_COLUMN(method, type, field)                                                     \
    MappedColumn<type> MappedTopView::method() const                                               \
    {                                                                                              \
        return column<type>(TopViewArray::field);                                                  \
    }

    BF_TOPVIEW_COLUMN(atoms, AtomRecord, atoms)
    BF_TOPVIEW_COLUMN(alias_offsets, std::uint64_t, alias_offsets)
    BF_TOPVIEW_COLUMN(alias_raws, std::uint64_t, alias_raws)
    BF_TOPVIEW_COLUMN(pair_factors, PairFactorRecord, pair_factors)
    BF_TOPVIEW_COLUMN(cliques, CliqueFactorRecord, cliques)
    BF_TOPVIEW_COLUMN(clique_endpoints, std::uint32_t, clique_endpoints)
    BF_TOPVIEW_COLUMN(clique_exceptions, CliqueExceptionRecord, clique_exceptions)
    BF_TOPVIEW_COLUMN(oriented_relations, OrientedRelationRecord, oriented_relations)
    BF_TOPVIEW_COLUMN(oriented_rc_order, std::uint64_t, oriented_rc_order)

#undef BF_TOPVIEW_COLUMN

    PairFactorCursor MappedTopView::pair_cursor() const
    {
        return {pair_factors(), header().global_pair_begin};
    }

    CliqueFactorCursor MappedTopView::clique_cursor() const
    {
        return {cliques(), header().global_clique_begin};
    }

    OrientedRelationCursor MappedTopView::oriented_relation_cursor() const
    {
        return {oriented_relations(), header().global_relation_begin};
    }

    void MappedTopView::validate_full() const
    {
        if (!valid_)
            throw std::runtime_error("TOPVIEW is not bound");
        const auto atom_column = atoms();
        const auto offset_column = alias_offsets();
        const auto alias_column = alias_raws();
        const auto pair_column = pair_factors();
        const auto clique_column = cliques();
        const auto endpoint_column = clique_endpoints();
        const auto exception_column = clique_exceptions();
        const auto relation_column = oriented_relations();
        const auto rc_order_column = oriented_rc_order();

        const auto rank = [&](std::uint32_t atom) -> std::uint64_t
        {
            if (atom >= atom_column.size)
                fail("mapped atom reference");
            return atom_column.at(atom).canonical_name_rank;
        };
        const auto relation_output_key = [&](const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                rank(relation.first_atom), relation.first_reverse, rank(relation.second_atom),
                relation.second_reverse};
        };
        const auto relation_rc_key = [&](const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                rank(relation.second_atom), static_cast<std::uint8_t>(1u - relation.second_reverse),
                rank(relation.first_atom), static_cast<std::uint8_t>(1u - relation.first_reverse)};
        };

        if (offset_column.size != atom_column.size + 1u || offset_column.at(0u) != 0u ||
            offset_column.at(offset_column.size - 1u) != alias_column.size)
        {
            fail("mapped alias offsets");
        }
        for (std::uint64_t i = 0u; i != atom_column.size; ++i)
        {
            const auto &atom = atom_column.at(i);
            if (atom.reserved != 0u || atom.canonical_name_rank >= header_.canonical_name_count ||
                atom.representative_global_raw >= header_.global_node_count ||
                (i != 0u && atom_column.at(i - 1u).canonical_name_rank >= atom.canonical_name_rank))
            {
                fail("mapped atom order or binding");
            }
            const std::uint64_t begin = offset_column.at(i);
            const std::uint64_t end = offset_column.at(i + 1u);
            if (begin >= end || end > alias_column.size ||
                alias_column.at(begin) != atom.representative_global_raw)
            {
                fail("mapped atom alias range");
            }
            for (std::uint64_t j = begin; j != end; ++j)
            {
                const std::uint64_t raw = alias_column.at(j);
                if (raw >= header_.global_node_count ||
                    (j != begin && alias_column.at(j - 1u) >= raw))
                {
                    fail("mapped atom aliases");
                }
            }
        }

        const auto pair_key = [&](const PairFactorRecord &pair) {
            return std::pair<std::uint64_t, std::uint64_t>{rank(pair.first_atom),
                                                           rank(pair.second_atom)};
        };
        for (std::uint64_t i = 0u; i != pair_column.size; ++i)
        {
            const auto &pair = pair_column.at(i);
            if (pair.first_atom >= atom_column.size || pair.second_atom >= atom_column.size ||
                pair.first_atom >= pair.second_atom || pair.flags != 0u || pair.reserved != 0u ||
                !valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                (pair.topology_mask & predicate_two_sep) == 0u ||
                (i != 0u && !(pair_key(pair_column.at(i - 1u)) < pair_key(pair))))
            {
                fail("mapped pair factors are not sorted/reduced");
            }
        }

        const auto compare_cliques =
            [&](const CliqueFactorRecord &left, const CliqueFactorRecord &right)
        {
            const std::uint64_t common =
                std::min<std::uint64_t>(left.endpoints_count, right.endpoints_count);
            for (std::uint64_t j = 0u; j != common; ++j)
            {
                const auto l = rank(endpoint_column.at(left.endpoints_begin + j));
                const auto r = rank(endpoint_column.at(right.endpoints_begin + j));
                if (l < r)
                    return -1;
                if (r < l)
                    return 1;
            }
            if (left.endpoints_count < right.endpoints_count)
                return -1;
            if (right.endpoints_count < left.endpoints_count)
                return 1;
            return 0;
        };
        std::uint64_t endpoint_cursor = 0u;
        std::uint64_t exception_cursor = 0u;
        for (std::uint64_t i = 0u; i != clique_column.size; ++i)
        {
            const auto &clique = clique_column.at(i);
            if (clique.endpoints_begin != endpoint_cursor ||
                clique.exceptions_begin != exception_cursor || clique.endpoints_count < 2u ||
                clique.flags != 0u || clique.reserved != 0u ||
                !valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & predicate_two_sep) == 0u)
            {
                fail("mapped clique header");
            }
            endpoint_cursor =
                add(endpoint_cursor, clique.endpoints_count, "mapped clique endpoint range");
            exception_cursor =
                add(exception_cursor, clique.exceptions_count, "mapped clique exception range");
            if (endpoint_cursor > endpoint_column.size || exception_cursor > exception_column.size)
            {
                fail("mapped clique range");
            }
            for (std::uint64_t j = 0u; j != clique.endpoints_count; ++j)
            {
                const std::uint32_t atom = endpoint_column.at(clique.endpoints_begin + j);
                if (atom >= atom_column.size ||
                    (j != 0u && endpoint_column.at(clique.endpoints_begin + j - 1u) >= atom))
                {
                    fail("mapped clique endpoint order");
                }
            }
            const CliqueExceptionRecord *previous = nullptr;
            for (std::uint64_t j = 0u; j != clique.exceptions_count; ++j)
            {
                const auto &exception = exception_column.at(clique.exceptions_begin + j);
                const std::uint8_t effective = exception.topology_override == topology_mask_inherit
                                                   ? clique.topology_mask
                                                   : exception.topology_override;
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
                    (effective & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (previous != nullptr &&
                     std::pair{previous->first_index, previous->second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("mapped clique exceptions");
                }
                previous = &exception;
            }
            if (i != 0u && compare_cliques(clique_column.at(i - 1u), clique) >= 0)
            {
                fail("mapped cliques are not sorted/reduced");
            }
        }
        if (endpoint_cursor != endpoint_column.size || exception_cursor != exception_column.size)
        {
            fail("mapped unowned clique columns");
        }

        for (std::uint64_t i = 0u; i != relation_column.size; ++i)
        {
            const auto &relation = relation_column.at(i);
            if (relation.first_atom >= atom_column.size ||
                relation.second_atom >= atom_column.size ||
                relation.first_atom == relation.second_atom || relation.first_reverse > 1u ||
                relation.second_reverse > 1u || relation.reserved != 0u ||
                (relation.flags & ~allowed_oriented_relation_flags) != 0u ||
                !valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
            {
                fail("mapped oriented relation");
            }
            const bool ordered = (relation.flags & oriented_relation_ordered_flag) != 0u;
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (!ordered || (relation.topology_mask & predicate_superbubble) == 0u ||
                    (relation.topology_mask & predicate_ultrabubble) != 0u)
                {
                    fail("mapped directed superbubble relation");
                }
            }
            else if (relation.kind == OrientedRelationKind::signed_ultrabubble)
            {
                if (ordered || (relation.topology_mask & predicate_ultrabubble) == 0u ||
                    (relation.topology_mask & predicate_snarl) == 0u ||
                    relation_rc_key(relation) < relation_output_key(relation))
                {
                    fail("mapped signed ultrabubble relation");
                }
            }
            else
            {
                fail("mapped oriented relation kind");
            }
            if (i != 0u &&
                !(relation_output_key(relation_column.at(i - 1u)) < relation_output_key(relation)))
            {
                fail("mapped oriented relations are not output ordered");
            }
        }

        // One linear scan checks that rc_order is a permutation with one relation per reverse complement group
        if (rc_order_column.size != relation_column.size)
        {
            fail("mapped oriented RC permutation count");
        }
        using RelationKey = std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>;
        RelationKey previous_group{};
        bool have_previous_group = false;
        bool group_has_directed = false;
        bool group_has_ultrabubble = false;
        for (std::uint64_t i = 0u; i != rc_order_column.size; ++i)
        {
            const std::uint64_t index = rc_order_column.at(i);
            if (index >= relation_column.size)
            {
                fail("mapped oriented RC permutation index");
            }
            const auto &relation = relation_column.at(index);
            const RelationKey group =
                std::min(relation_output_key(relation), relation_rc_key(relation));
            if (have_previous_group && group < previous_group)
            {
                fail("mapped oriented RC groups are not sorted");
            }
            if (!have_previous_group || previous_group < group)
            {
                group_has_directed = false;
                group_has_ultrabubble = false;
            }
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (group_has_directed)
                {
                    fail("mapped oriented RC group has multiple directed relations");
                }
                group_has_directed = true;
            }
            else
            {
                if (group_has_ultrabubble)
                {
                    fail("mapped oriented RC group has multiple ultrabubbles");
                }
                group_has_ultrabubble = true;
            }
            previous_group = group;
            have_previous_group = true;
        }
    }

}

// Builds the in memory table of bubble results from the SPQR trees, one part of the index
// at a time, then merges the parts.
namespace spqr_partition_index::top_view::writer
{
    namespace
    {

        static_assert(haplobubble::TopologySnarl == predicate_snarl);
        static_assert(haplobubble::TopologySuperbubble == predicate_superbubble);
        static_assert(haplobubble::TopologyUltrabubble == predicate_ultrabubble);
        static_assert(haplobubble::TopologyTwoSep == predicate_two_sep);

        [[noreturn]] void fail(const char *message)
        {
            throw std::runtime_error(std::string("cannot build TOPVIEW: ") + message);
        }

        std::size_t native_size(std::uint64_t value)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail("host address width");
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *message)
        {
            if (left > invalid_u64 - right)
                fail(message);
            return left + right;
        }

        std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char *message)
        {
            if (left != 0u && right > invalid_u64 / left)
                fail(message);
            return left * right;
        }

        struct SignedKey
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint8_t first_reverse = 0;
            std::uint8_t second_reverse = 0;
        };

        bool operator<(const SignedKey &left, const SignedKey &right) noexcept
        {
            return std::tie(left.first, left.first_reverse, left.second, left.second_reverse) <
                   std::tie(right.first, right.first_reverse, right.second, right.second_reverse);
        }

        bool operator==(const SignedKey &left, const SignedKey &right) noexcept
        {
            return left.first == right.first && left.second == right.second &&
                   left.first_reverse == right.first_reverse &&
                   left.second_reverse == right.second_reverse;
        }

        SignedKey reverse_complement(SignedKey value) noexcept
        {
            return {value.second, value.first, static_cast<std::uint8_t>(value.second_reverse ^ 1u),
                    static_cast<std::uint8_t>(value.first_reverse ^ 1u)};
        }

        SignedKey canonical_rc(SignedKey value) noexcept
        {
            const SignedKey reverse = reverse_complement(value);
            return reverse < value ? reverse : value;
        }

        struct PendingException
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint64_t covered = 0;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
        };

        bool exception_key_less(const PendingException &left,
                                const PendingException &right) noexcept
        {
            return std::tie(left.first, left.second) < std::tie(right.first, right.second);
        }

        struct FinalClique
        {
            std::vector<std::uint32_t> endpoints;
            std::vector<CliqueExceptionRecord> exceptions;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
        };

        // One lookup per index part. Its size follows the names this part uses, not all names
        class AtomLookup
        {
          public:
            explicit AtomLookup(const std::vector<std::uint32_t> &used)
            {
                if (used.size() >= invalid_id ||
                    used.size() > (std::numeric_limits<std::size_t>::max() - 1u) / 2u)
                {
                    fail("atom lookup exceeds u32 or host capacity");
                }
                std::size_t capacity = 1u;
                while (capacity < used.size() * 2u + 1u)
                {
                    if (capacity > std::numeric_limits<std::size_t>::max() / 2u)
                        fail("atom lookup capacity overflow");
                    capacity *= 2u;
                }
                keys_.assign(capacity, invalid_id);
                values_.assign(capacity, invalid_id);
                mask_ = capacity - 1u;
                for (std::size_t i = 0; i != used.size(); ++i)
                {
                    std::size_t slot = hash(used[i]) & mask_;
                    while (keys_[slot] != invalid_id)
                        slot = (slot + 1u) & mask_;
                    keys_[slot] = used[i];
                    values_[slot] = static_cast<std::uint32_t>(i);
                }
            }

            std::uint32_t at(std::uint32_t rank) const
            {
                std::size_t slot = hash(rank) & mask_;
                for (;;)
                {
                    if (keys_[slot] == rank)
                        return values_[slot];
                    if (keys_[slot] == invalid_id)
                        fail("unbound atom rank");
                    slot = (slot + 1u) & mask_;
                }
            }

          private:
            static std::size_t hash(std::uint32_t value) noexcept
            {
                std::uint64_t x = value;
                x ^= x >> 16u;
                x *= 0x7feb352dULL;
                x ^= x >> 15u;
                x *= 0x846ca68bULL;
                x ^= x >> 16u;
                return static_cast<std::size_t>(x);
            }
            std::vector<std::uint32_t> keys_;
            std::vector<std::uint32_t> values_;
            std::size_t mask_ = 0u;
        };

        bool final_clique_less(const FinalClique &left, const FinalClique &right) noexcept
        {
            return std::lexicographical_compare(left.endpoints.begin(), left.endpoints.end(),
                                                right.endpoints.begin(), right.endpoints.end());
        }

        std::uint8_t effective_topology(const FinalClique &clique, std::uint32_t first,
                                        std::uint32_t second, std::uint8_t *nontrivial)
        {
            const auto found = std::lower_bound(
                clique.exceptions.begin(), clique.exceptions.end(), std::pair{first, second},
                [](const CliqueExceptionRecord &value,
                   const std::pair<std::uint32_t, std::uint32_t> &key)
                { return std::pair{value.first_index, value.second_index} < key; });
            if (found == clique.exceptions.end() || found->first_index != first ||
                found->second_index != second)
            {
                *nontrivial = clique.nontrivial;
                return clique.topology;
            }
            *nontrivial = found->nontrivial_mask;
            return found->topology_override == topology_mask_inherit ? clique.topology
                                                                     : found->topology_override;
        }

        FinalClique merge_clique_group(std::vector<FinalClique> &cliques, std::size_t begin,
                                       std::size_t end)
        {
            FinalClique merged;
            merged.endpoints = cliques[begin].endpoints;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> keys;
            for (std::size_t i = begin; i != end; ++i)
            {
                merged.topology = static_cast<std::uint8_t>(merged.topology | cliques[i].topology);
                merged.nontrivial =
                    static_cast<std::uint8_t>(merged.nontrivial | cliques[i].nontrivial);
                for (const auto &exception : cliques[i].exceptions)
                {
                    keys.emplace_back(exception.first_index, exception.second_index);
                }
            }
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            for (const auto &key : keys)
            {
                std::uint8_t topology = 0;
                std::uint8_t nontrivial = 0;
                for (std::size_t i = begin; i != end; ++i)
                {
                    std::uint8_t local_nontrivial = 0;
                    topology = static_cast<std::uint8_t>(
                        topology |
                        effective_topology(cliques[i], key.first, key.second, &local_nontrivial));
                    nontrivial = static_cast<std::uint8_t>(nontrivial | local_nontrivial);
                }
                if (topology != merged.topology || nontrivial != merged.nontrivial)
                {
                    merged.exceptions.push_back({key.first, key.second, topology, nontrivial, 0u});
                }
            }
            return merged;
        }

    }

    struct ShardFactBuffer::RankedPair
    {
        std::uint32_t first = 0;
        std::uint32_t second = 0;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
    };

    struct ShardFactBuffer::RankedClique
    {
        std::vector<std::uint32_t> endpoints;
        std::vector<CliqueExceptionRecord> exceptions;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
    };

    struct ShardFactBuffer::RankedRelation
    {
        SignedKey key{};
        OrientedRelationKind kind = OrientedRelationKind::directed_superbubble;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
    };

    struct ShardFactBuffer::RawClique
    {
        std::vector<std::uint64_t> endpoints;
        std::vector<haplobubble::spqr_topology::RawTopologyCliqueException> exceptions;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
        std::uint64_t factor_id = 0;
    };

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(
        std::uint64_t global_node_count, std::uint64_t canonical_name_count,
        std::array<std::uint8_t, 32> node_namespace_fingerprint,
        std::vector<std::uint32_t> canonical_rank_by_global_raw,
        std::vector<std::uint64_t> alias_offsets, std::vector<std::uint64_t> alias_raws)
        : global_node_count_(global_node_count), canonical_name_count_(canonical_name_count),
          node_namespace_fingerprint_(node_namespace_fingerprint),
          canonical_rank_by_global_raw_(std::move(canonical_rank_by_global_raw)),
          alias_offsets_(std::move(alias_offsets)), alias_raws_(std::move(alias_raws))
    {
        validate_full();
    }

    void CanonicalNameNamespaceStorage::validate_full() const
    {
        if (global_node_count_ == 0u || canonical_name_count_ == 0u ||
            canonical_name_count_ > invalid_id ||
            canonical_rank_by_global_raw_.size() != native_size(global_node_count_) ||
            alias_offsets_.size() != native_size(canonical_name_count_) + 1u ||
            alias_offsets_.empty() || alias_offsets_.front() != 0u ||
            alias_offsets_.back() != alias_raws_.size() ||
            alias_raws_.size() != native_size(global_node_count_) ||
            !fingerprint_is_nonzero(node_namespace_fingerprint_))
        {
            fail("invalid canonical name namespace header");
        }
        std::uint64_t alias_bound = 0u;
        for (std::uint64_t rank = 0; rank != canonical_name_count_; ++rank)
        {
            const std::uint64_t begin = alias_offsets_[native_size(rank)];
            const std::uint64_t end = alias_offsets_[native_size(rank + 1u)];
            if (begin >= end || end > alias_raws_.size())
            {
                fail("empty or invalid alias span");
            }
            for (std::uint64_t i = begin; i != end; ++i)
            {
                const std::uint64_t raw = alias_raws_[native_size(i)];
                if (raw >= global_node_count_ ||
                    canonical_rank_by_global_raw_[native_size(raw)] != rank ||
                    (i != begin && alias_raws_[native_size(i - 1u)] >= raw))
                {
                    fail("invalid canonical alias binding");
                }
                alias_bound = checked_add(alias_bound, 1u, "canonical alias count overflow");
            }
        }
        std::uint64_t dense_bound = 0u;
        for (std::uint64_t raw = 0; raw != global_node_count_; ++raw)
        {
            const std::uint32_t rank_value = canonical_rank_by_global_raw_[native_size(raw)];
            if (rank_value == invalid_id || rank_value >= canonical_name_count_)
            {
                fail("raw canonical rank is outside namespace");
            }
            dense_bound = checked_add(dense_bound, 1u, "raw canonical binding count overflow");
        }
        if (alias_bound != global_node_count_ || alias_bound != dense_bound ||
            alias_bound != alias_raws_.size())
        {
            fail("canonical alias certificate count mismatch");
        }
    }

    ValidatedCanonicalNameNamespaceView CanonicalNameNamespaceStorage::view() const noexcept
    {
        ValidatedCanonicalNameNamespaceView result;
        result.storage_ = this;
        result.global_node_count = global_node_count_;
        result.canonical_name_count = canonical_name_count_;
        result.node_namespace_fingerprint = node_namespace_fingerprint_;
        result.canonical_rank_by_raw = canonical_rank_by_global_raw_.data();
        result.alias_offsets = alias_offsets_.data();
        result.alias_raws = alias_raws_.data();
        result.alias_raw_count = alias_raws_.size();
        return result;
    }

    void ValidatedCanonicalNameNamespaceView::require_bound() const
    {
        if (storage_ == nullptr || global_node_count != storage_->global_node_count_ ||
            canonical_name_count != storage_->canonical_name_count_ ||
            node_namespace_fingerprint != storage_->node_namespace_fingerprint_ ||
            canonical_rank_by_raw != storage_->canonical_rank_by_global_raw_.data() ||
            alias_offsets != storage_->alias_offsets_.data() ||
            alias_raws != storage_->alias_raws_.data() ||
            alias_raw_count != storage_->alias_raws_.size())
        {
            fail("canonical namespace view is unbound or owner changed");
        }
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::graph_nodes() const
    {
        require_bound();
        return global_node_count;
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::canonical_names() const
    {
        require_bound();
        return canonical_name_count;
    }

    std::uint32_t ValidatedCanonicalNameNamespaceView::rank(std::uint64_t global_raw) const
    {
        require_bound();
        if (global_raw >= global_node_count)
            fail("raw endpoint is out of range");
        const std::uint32_t result = canonical_rank_by_raw[native_size(global_raw)];
        if (result == invalid_id || result >= canonical_name_count)
        {
            fail("raw endpoint has no canonical scientific name");
        }
        return result;
    }

    CanonicalAliasSpan
    ValidatedCanonicalNameNamespaceView::aliases(std::uint32_t canonical_rank) const
    {
        require_bound();
        if (canonical_rank >= canonical_name_count)
        {
            fail("canonical alias rank is out of range");
        }
        const std::uint64_t begin = alias_offsets[canonical_rank];
        const std::uint64_t end = alias_offsets[canonical_rank + 1u];
        if (begin >= end || end > alias_raw_count)
        {
            fail("canonical alias span is invalid");
        }
        return {alias_raws + native_size(begin), end - begin};
    }

    ShardFactBuffer::ShardFactBuffer(const ValidatedCanonicalNameNamespaceView &names)
        : names_(names)
    {
        names_.require_bound();
    }

    ShardFactBuffer::~ShardFactBuffer() = default;
    ShardFactBuffer::ShardFactBuffer(ShardFactBuffer &&) noexcept = default;
    ShardFactBuffer &ShardFactBuffer::operator=(ShardFactBuffer &&) noexcept = default;

    bool ShardFactBuffer::empty() const noexcept
    {
        return universe_pairs_.empty() && universe_cliques_.empty() && overlay_pairs_.empty() &&
               overlay_cliques_.empty() && ultrabubble_events_.empty() &&
               superbubble_events_.empty();
    }

    ShardWorkerBuffers::ShardWorkerBuffers(const ValidatedCanonicalNameNamespaceView &names,
                                           std::uint32_t workers)
    {
        if (workers == 0u)
            fail("worker buffer count is zero");
        buffers_.reserve(workers);
        for (std::uint32_t worker = 0; worker != workers; ++worker)
            buffers_.emplace_back(names);
    }

    ShardFactBuffer &ShardWorkerBuffers::at(std::uint32_t worker_index)
    {
        if (worker_index >= buffers_.size())
            fail("worker index is outside its shard buffer array");
        return buffers_[worker_index];
    }

    std::vector<ShardFactBuffer> ShardWorkerBuffers::release() &&
    {
        return std::move(buffers_);
    }

    void ShardFactBuffer::push(const haplobubble::CanonicalTwoSepOccurrence &occurrence)
    {
        if (occurrence.key.lo >= occurrence.key.hi)
        {
            fail("invalid canonical 2sep pair");
        }
        universe_pairs_.push_back(occurrence.key);
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
    }

    void ShardFactBuffer::push_clique(const haplobubble::CanonicalTwoSepCliqueView &clique)
    {
        if (clique.endpoint_count >= invalid_id || clique.full_exclusion_count >= invalid_id)
        {
            fail("canonical 2sep clique exceeds u32 index space");
        }
        constexpr std::uint8_t two_sep = predicate_two_sep;
        const haplobubble::spqr_topology::RawTopologyCliqueView checked{
            clique.endpoints,       clique.endpoint_count,      two_sep, two_sep, clique.block,
            clique.full_exclusions, clique.full_exclusion_count};
        haplobubble::spqr_topology::require_valid(checked);
        for (std::uint64_t i = 0; i != clique.full_exclusion_count; ++i)
        {
            const auto &exclusion = clique.full_exclusions[i];
            if (haplobubble::spqr_topology::effective_topology_mask(exclusion, two_sep) != 0u ||
                exclusion.nontrivial_topology_mask != 0u)
            {
                fail("canonical 2sep clique exception is not a full exclusion");
            }
        }
        RawClique owned;
        owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
        if (clique.full_exclusion_count != 0u)
        {
            owned.exceptions.assign(clique.full_exclusions,
                                    clique.full_exclusions + clique.full_exclusion_count);
        }
        owned.topology = two_sep;
        owned.nontrivial = two_sep;
        owned.factor_id = clique.block;
        universe_cliques_.push_back(std::move(owned));
        counts_.clique_factors =
            checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
        counts_.clique_endpoints = checked_add(counts_.clique_endpoints, clique.endpoint_count,
                                               "clique endpoint count overflow");
        counts_.clique_exceptions =
            checked_add(counts_.clique_exceptions, clique.full_exclusion_count,
                        "clique exception count overflow");
    }

    void ShardFactBuffer::push_pair(const haplobubble::spqr_topology::RawTopologyPair &pair)
    {
        haplobubble::spqr_topology::require_valid(pair);
        overlay_pairs_.push_back(pair);
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
    }

    void
    ShardFactBuffer::push_clique(const haplobubble::spqr_topology::RawTopologyCliqueView &clique)
    {
        haplobubble::spqr_topology::require_valid(clique);
        if (clique.endpoint_count >= invalid_id || clique.exception_count >= invalid_id)
        {
            fail("raw topology clique exceeds u32 index space");
        }
        RawClique owned;
        owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
        if (clique.exception_count != 0u)
        {
            owned.exceptions.assign(clique.exceptions, clique.exceptions + clique.exception_count);
        }
        owned.topology = clique.topology_mask;
        owned.nontrivial = clique.nontrivial_topology_mask;
        owned.factor_id = clique.factor_id;
        overlay_cliques_.push_back(std::move(owned));
        counts_.clique_factors =
            checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
        counts_.clique_endpoints = checked_add(counts_.clique_endpoints, clique.endpoint_count,
                                               "clique endpoint count overflow");
        counts_.clique_exceptions = checked_add(counts_.clique_exceptions, clique.exception_count,
                                                "clique exception count overflow");
    }

    void ShardFactBuffer::push(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event)
    {
        if (event.first_raw_ordinal == event.second_raw_ordinal || event.first_sign > 1u ||
            event.second_sign > 1u ||
            !haplobubble::spqr_topology::valid_topology_masks(event.topology_mask,
                                                              event.nontrivial_topology_mask) ||
            (event.topology_mask & predicate_ultrabubble) == 0u ||
            (event.topology_mask & predicate_snarl) == 0u)
        {
            fail("invalid signed ultrabubble event");
        }
        ultrabubble_events_.push_back(event);
        counts_.signed_ultrabubble_events = checked_add(counts_.signed_ultrabubble_events, 1u,
                                                        "signed ultrabubble event count overflow");
    }

    void ShardFactBuffer::push(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event)
    {
        if (event.source_global_raw_ordinal == event.target_global_raw_ordinal ||
            event.origin > haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::whole_block)
        {
            fail("invalid directed superbubble event");
        }
        superbubble_events_.push_back(event);
        counts_.directed_superbubble_events = checked_add(
            counts_.directed_superbubble_events, 1u, "directed superbubble event count overflow");
    }

    TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &names,
                               const ShardBinding &binding,
                               std::vector<ShardFactBuffer> &&worker_buffers)
    {
        names.require_bound();
        if (binding.shard_index == invalid_u64 || binding.shard_node_count == 0u ||
            binding.shard_node_count > names.global_node_count || binding.global_pair_begin != 0u ||
            binding.global_clique_begin != 0u || binding.global_relation_begin != 0u)
        {
            fail("invalid logical shard binding");
        }

        using RawClique = ShardFactBuffer::RawClique;
        std::vector<haplobubble::CanonicalTwoSepKey> universe_pairs;
        std::vector<RawClique> universe_cliques;
        std::vector<haplobubble::spqr_topology::RawTopologyPair> overlay_pairs;
        std::vector<RawClique> overlay_cliques;
        std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent> ub_events;
        std::vector<haplobubble::spqr_topology::DirectedRawSuperbubbleEvent> sb_events;
        const auto append = [](auto &target, auto &source)
        {
            target.insert(target.end(), std::make_move_iterator(source.begin()),
                          std::make_move_iterator(source.end()));
            source.clear();
        };
        for (ShardFactBuffer &worker : worker_buffers)
        {
            worker.names_.require_bound();
            if (worker.names_.storage_ != names.storage_ ||
                worker.names_.node_namespace_fingerprint != names.node_namespace_fingerprint ||
                worker.names_.canonical_name_count != names.canonical_name_count)
            {
                fail("mixed canonical namespaces");
            }
            append(universe_pairs, worker.universe_pairs_);
            append(universe_cliques, worker.universe_cliques_);
            append(overlay_pairs, worker.overlay_pairs_);
            append(overlay_cliques, worker.overlay_cliques_);
            append(ub_events, worker.ultrabubble_events_);
            append(sb_events, worker.superbubble_events_);
        }
        std::sort(universe_pairs.begin(), universe_pairs.end());
        universe_pairs.erase(std::unique(universe_pairs.begin(), universe_pairs.end()),
                             universe_pairs.end());
        if (universe_pairs.size() >= invalid_id || universe_cliques.size() >= invalid_id)
        {
            fail("raw 2sep factor catalogue exceeds u32 index space");
        }

        struct RawMaskMatch
        {
            bool endpoints = false;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
        };
        const auto raw_clique_match =
            [](const RawClique &clique, std::uint64_t first, std::uint64_t second)
        {
            RawMaskMatch result;
            const auto first_it =
                std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), first);
            const auto second_it =
                std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), second);
            if (first_it == clique.endpoints.end() || *first_it != first ||
                second_it == clique.endpoints.end() || *second_it != second)
            {
                return result;
            }
            std::uint64_t first_index = first_it - clique.endpoints.begin();
            std::uint64_t second_index = second_it - clique.endpoints.begin();
            if (second_index < first_index)
                std::swap(first_index, second_index);
            result.endpoints = true;
            result.topology = clique.topology;
            result.nontrivial = clique.nontrivial;
            const auto found = std::lower_bound(
                clique.exceptions.begin(), clique.exceptions.end(),
                std::pair{first_index, second_index}, [](const auto &value, const auto &key)
                { return std::pair{value.first_index, value.second_index} < key; });
            if (found != clique.exceptions.end() && found->first_index == first_index &&
                found->second_index == second_index)
            {
                result.topology =
                    haplobubble::spqr_topology::effective_topology_mask(*found, clique.topology);
                result.nontrivial = found->nontrivial_topology_mask;
            }
            return result;
        };

        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> clique_incidence;
        for (std::uint32_t index = 0; index != universe_cliques.size(); ++index)
        {
            for (std::uint64_t raw : universe_cliques[index].endpoints)
                clique_incidence[raw].push_back(index);
        }
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> pair_incidence;
        for (std::uint32_t index = 0; index != universe_pairs.size(); ++index)
        {
            pair_incidence[universe_pairs[index].lo].push_back(index);
            pair_incidence[universe_pairs[index].hi].push_back(index);
        }
        const auto raw_pair_in_universe = [&](std::uint64_t first, std::uint64_t second)
        {
            if (second < first)
                std::swap(first, second);
            if (std::binary_search(universe_pairs.begin(), universe_pairs.end(),
                                   haplobubble::CanonicalTwoSepKey{first, second}))
            {
                return true;
            }
            const auto found = clique_incidence.find(first);
            if (found == clique_incidence.end())
                return false;
            for (std::uint32_t index : found->second)
            {
                const RawMaskMatch match = raw_clique_match(universe_cliques[index], first, second);
                if (match.endpoints && match.topology != 0u)
                    return true;
            }
            return false;
        };

        std::vector<ShardFactBuffer::RankedPair> pairs;
        std::vector<ShardFactBuffer::RankedClique> cliques;
        std::vector<ShardFactBuffer::RankedRelation> relations;
        const auto project_pair = [&](std::uint64_t first_raw, std::uint64_t second_raw,
                                      std::uint8_t topology, std::uint8_t nontrivial)
        {
            std::uint32_t first = names.rank(first_raw);
            std::uint32_t second = names.rank(second_raw);
            if (first == second)
                return;
            if (second < first)
                std::swap(first, second);
            pairs.push_back({first, second, topology, nontrivial});
        };
        const auto project_clique = [&](const RawClique &source)
        {
            struct Endpoint
            {
                std::uint32_t rank = 0;
                std::uint32_t raw_index = 0;
            };
            if (source.endpoints.size() >= invalid_id)
            {
                fail("projected clique exceeds u32 index space");
            }
            std::vector<Endpoint> projected;
            projected.reserve(source.endpoints.size());
            for (std::uint32_t i = 0; i != source.endpoints.size(); ++i)
                projected.push_back({names.rank(source.endpoints[i]), i});
            std::sort(projected.begin(), projected.end(),
                      [](const Endpoint &left, const Endpoint &right) {
                          return std::tie(left.rank, left.raw_index) <
                                 std::tie(right.rank, right.raw_index);
                      });
            ShardFactBuffer::RankedClique result;
            std::vector<std::uint32_t> canonical_index(source.endpoints.size(), invalid_id);
            std::vector<std::uint64_t> multiplicity;
            for (const Endpoint &endpoint : projected)
            {
                if (result.endpoints.empty() || result.endpoints.back() != endpoint.rank)
                {
                    result.endpoints.push_back(endpoint.rank);
                    multiplicity.push_back(0u);
                }
                const std::uint32_t local =
                    static_cast<std::uint32_t>(result.endpoints.size() - 1u);
                canonical_index[endpoint.raw_index] = local;
                ++multiplicity[local];
            }
            if (result.endpoints.size() < 2u)
                return;
            result.topology = source.topology;
            result.nontrivial = source.nontrivial;
            std::vector<PendingException> pending;
            pending.reserve(source.exceptions.size());
            for (const auto &exception : source.exceptions)
            {
                std::uint32_t first = canonical_index[exception.first_index];
                std::uint32_t second = canonical_index[exception.second_index];
                if (first == second)
                    continue;
                if (second < first)
                    std::swap(first, second);
                pending.push_back({first, second, 1u,
                                   haplobubble::spqr_topology::effective_topology_mask(
                                       exception, source.topology),
                                   exception.nontrivial_topology_mask});
            }
            std::sort(pending.begin(), pending.end(), exception_key_less);
            std::size_t out = 0u;
            for (const PendingException &current : pending)
            {
                if (out != 0u && pending[out - 1u].first == current.first &&
                    pending[out - 1u].second == current.second)
                {
                    auto &previous = pending[out - 1u];
                    previous.covered = checked_add(previous.covered, 1u,
                                                   "clique alias exception multiplicity overflow");
                    previous.topology =
                        static_cast<std::uint8_t>(previous.topology | current.topology);
                    previous.nontrivial =
                        static_cast<std::uint8_t>(previous.nontrivial | current.nontrivial);
                }
                else
                {
                    pending[out++] = current;
                }
            }
            pending.resize(out);
            for (PendingException &current : pending)
            {
                const std::uint64_t combinations =
                    checked_mul(multiplicity[current.first], multiplicity[current.second],
                                "clique alias cross-product overflow");
                if (current.covered > combinations)
                    fail("clique exception exceeds alias cross-product");
                if (current.covered != combinations)
                {
                    current.topology =
                        static_cast<std::uint8_t>(current.topology | result.topology);
                    current.nontrivial =
                        static_cast<std::uint8_t>(current.nontrivial | result.nontrivial);
                }
                if (current.topology != result.topology || current.nontrivial != result.nontrivial)
                {
                    result.exceptions.push_back(
                        {current.first, current.second, current.topology, current.nontrivial, 0u});
                }
            }
            cliques.push_back(std::move(result));
        };

        for (const auto &pair : universe_pairs)
        {
            project_pair(pair.lo, pair.hi, predicate_two_sep, predicate_two_sep);
        }
        for (const RawClique &clique : universe_cliques)
            project_clique(clique);

        for (const auto &pair : overlay_pairs)
        {
            if (!raw_pair_in_universe(pair.lo, pair.hi))
                continue;
            project_pair(
                pair.lo, pair.hi, static_cast<std::uint8_t>(predicate_two_sep | pair.topology_mask),
                static_cast<std::uint8_t>(predicate_two_sep | pair.nontrivial_topology_mask));
        }

        struct PendingRawException
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
            bool excluded = false;
        };
        for (const RawClique &overlay : overlay_cliques)
        {
            std::unordered_map<std::uint32_t, std::uint8_t> pair_hits;
            std::unordered_map<std::uint32_t, std::uint32_t> clique_hits;
            for (std::uint64_t raw : overlay.endpoints)
            {
                const auto pair_found = pair_incidence.find(raw);
                if (pair_found != pair_incidence.end())
                {
                    for (std::uint32_t index : pair_found->second)
                        ++pair_hits[index];
                }
                const auto clique_found = clique_incidence.find(raw);
                if (clique_found != clique_incidence.end())
                {
                    for (std::uint32_t index : clique_found->second)
                        ++clique_hits[index];
                }
            }
            for (const auto &hit : pair_hits)
            {
                if (hit.second != 2u)
                    continue;
                const auto &pair = universe_pairs[hit.first];
                const RawMaskMatch match = raw_clique_match(overlay, pair.lo, pair.hi);
                if (!match.endpoints || match.topology == 0u)
                    continue;
                project_pair(pair.lo, pair.hi,
                             static_cast<std::uint8_t>(predicate_two_sep | match.topology),
                             static_cast<std::uint8_t>(predicate_two_sep | match.nontrivial));
            }
            for (const auto &hit : clique_hits)
            {
                if (hit.second < 2u)
                    continue;
                const RawClique &universe = universe_cliques[hit.first];
                RawClique intersection;
                std::set_intersection(universe.endpoints.begin(), universe.endpoints.end(),
                                      overlay.endpoints.begin(), overlay.endpoints.end(),
                                      std::back_inserter(intersection.endpoints));
                if (intersection.endpoints.size() < 2u)
                    continue;
                intersection.topology =
                    static_cast<std::uint8_t>(predicate_two_sep | overlay.topology);
                intersection.nontrivial =
                    static_cast<std::uint8_t>(predicate_two_sep | overlay.nontrivial);
                std::vector<PendingRawException> exceptions;
                const auto add_exception =
                    [&](const RawClique &source, const auto &exception, bool universe_exclusion)
                {
                    const std::uint64_t first_raw = source.endpoints[exception.first_index];
                    const std::uint64_t second_raw = source.endpoints[exception.second_index];
                    const auto first_it = std::lower_bound(intersection.endpoints.begin(),
                                                           intersection.endpoints.end(), first_raw);
                    const auto second_it = std::lower_bound(
                        intersection.endpoints.begin(), intersection.endpoints.end(), second_raw);
                    if (first_it == intersection.endpoints.end() || *first_it != first_raw ||
                        second_it == intersection.endpoints.end() || *second_it != second_raw)
                        return;
                    std::uint32_t first = first_it - intersection.endpoints.begin();
                    std::uint32_t second = second_it - intersection.endpoints.begin();
                    if (second < first)
                        std::swap(first, second);
                    if (universe_exclusion)
                    {
                        exceptions.push_back({first, second, 0u, 0u, true});
                    }
                    else
                    {
                        const std::uint8_t effective =
                            haplobubble::spqr_topology::effective_topology_mask(exception,
                                                                                overlay.topology);
                        exceptions.push_back(
                            {first, second,
                             static_cast<std::uint8_t>(predicate_two_sep | effective),
                             static_cast<std::uint8_t>(predicate_two_sep |
                                                       exception.nontrivial_topology_mask),
                             false});
                    }
                };
                for (const auto &exception : universe.exceptions)
                    add_exception(universe, exception, true);
                for (const auto &exception : overlay.exceptions)
                    add_exception(overlay, exception, false);
                std::sort(exceptions.begin(), exceptions.end(),
                          [](const auto &left, const auto &right)
                          {
                              return std::tie(left.first, left.second, left.excluded) <
                                     std::tie(right.first, right.second, right.excluded);
                          });
                for (std::size_t begin = 0u; begin != exceptions.size();)
                {
                    std::size_t end = begin + 1u;
                    std::uint8_t topology = exceptions[begin].topology;
                    std::uint8_t nontrivial = exceptions[begin].nontrivial;
                    bool excluded = exceptions[begin].excluded;
                    while (end != exceptions.size() &&
                           exceptions[end].first == exceptions[begin].first &&
                           exceptions[end].second == exceptions[begin].second)
                    {
                        topology = static_cast<std::uint8_t>(topology | exceptions[end].topology);
                        nontrivial =
                            static_cast<std::uint8_t>(nontrivial | exceptions[end].nontrivial);
                        excluded = excluded || exceptions[end].excluded;
                        ++end;
                    }
                    if (excluded)
                    {
                        topology = 0u;
                        nontrivial = 0u;
                    }
                    if (topology != intersection.topology || nontrivial != intersection.nontrivial)
                    {
                        haplobubble::spqr_topology::RawTopologyCliqueException value{};
                        value.first_index = exceptions[begin].first;
                        value.second_index = exceptions[begin].second;
                        value.topology_mask_override = topology;
                        value.nontrivial_topology_mask = nontrivial;
                        intersection.exceptions.push_back(value);
                    }
                    begin = end;
                }
                const std::uint64_t possible =
                    checked_mul(intersection.endpoints.size(), intersection.endpoints.size() - 1u,
                                "intersection pair count overflow") /
                    2u;
                std::uint64_t excluded = 0u;
                for (const auto &exception : intersection.exceptions)
                {
                    if (haplobubble::spqr_topology::effective_topology_mask(
                            exception, intersection.topology) == 0u)
                    {
                        ++excluded;
                    }
                }
                if (excluded != possible)
                    project_clique(intersection);
            }
        }

        for (const auto &event : ub_events)
        {
            if (!raw_pair_in_universe(event.first_raw_ordinal, event.second_raw_ordinal))
                continue;
            std::uint32_t first = names.rank(event.first_raw_ordinal);
            std::uint32_t second = names.rank(event.second_raw_ordinal);
            if (first == second)
                continue;
            const auto orientation = haplobubble::partition_ultrabubble_sides_to_handle_orientation(
                event.first_sign, event.second_sign);
            SignedKey key{first, second, static_cast<std::uint8_t>(orientation.first_reverse),
                          static_cast<std::uint8_t>(orientation.second_reverse)};
            relations.push_back({canonical_rc(key), OrientedRelationKind::signed_ultrabubble,
                                 static_cast<std::uint8_t>(event.topology_mask | predicate_snarl |
                                                           predicate_ultrabubble),
                                 event.nontrivial_topology_mask});
        }
        for (const auto &event : sb_events)
        {
            if (!raw_pair_in_universe(event.source_global_raw_ordinal,
                                      event.target_global_raw_ordinal))
                continue;
            std::uint32_t first = names.rank(event.source_global_raw_ordinal);
            std::uint32_t second = names.rank(event.target_global_raw_ordinal);
            if (first == second)
                continue;
            relations.push_back({{first, second, static_cast<std::uint8_t>(event.source_reverse),
                                  static_cast<std::uint8_t>(event.target_reverse)},
                                 OrientedRelationKind::directed_superbubble,
                                 predicate_superbubble,
                                 event.nontrivial ? predicate_superbubble : 0u});
        }
        std::vector<std::uint32_t> used_ranks;
        std::size_t clique_atom_count = 0u;
        for (const auto &clique : cliques)
        {
            if (clique.endpoints.size() >
                std::numeric_limits<std::size_t>::max() - clique_atom_count)
            {
                fail("clique atom reserve overflow");
            }
            clique_atom_count += clique.endpoints.size();
        }
        if (pairs.size() > std::numeric_limits<std::size_t>::max() / 2u ||
            relations.size() > std::numeric_limits<std::size_t>::max() / 2u ||
            pairs.size() * 2u > std::numeric_limits<std::size_t>::max() - relations.size() * 2u ||
            pairs.size() * 2u + relations.size() * 2u >
                std::numeric_limits<std::size_t>::max() - clique_atom_count)
        {
            fail("used atom reserve overflow");
        }
        used_ranks.reserve(pairs.size() * 2u + relations.size() * 2u + clique_atom_count);
        for (const auto &pair : pairs)
        {
            used_ranks.push_back(pair.first);
            used_ranks.push_back(pair.second);
        }
        for (const auto &clique : cliques)
        {
            used_ranks.insert(used_ranks.end(), clique.endpoints.begin(), clique.endpoints.end());
        }
        for (const auto &relation : relations)
        {
            used_ranks.push_back(relation.key.first);
            used_ranks.push_back(relation.key.second);
        }
        std::sort(used_ranks.begin(), used_ranks.end());
        used_ranks.erase(std::unique(used_ranks.begin(), used_ranks.end()), used_ranks.end());

        TopViewData result;
        result.shard_index = binding.shard_index;
        result.shard_offset = 0u;
        result.shard_size = 0u;
        result.global_node_count = names.global_node_count;
        result.shard_node_count = binding.shard_node_count;
        result.canonical_name_count = names.canonical_name_count;
        result.global_pair_begin = 0u;
        result.global_clique_begin = 0u;
        result.global_relation_begin = 0u;
        result.node_namespace_fingerprint = names.node_namespace_fingerprint;

        const AtomLookup local_by_rank(used_ranks);
        result.atoms.reserve(used_ranks.size());
        result.alias_offsets.reserve(used_ranks.size() + 1u);
        result.alias_offsets.push_back(0u);
        for (std::uint32_t rank : used_ranks)
        {
            if (rank >= names.canonical_name_count || result.atoms.size() >= invalid_id)
            {
                fail("atom rank is outside namespace");
            }
            const std::uint32_t local = static_cast<std::uint32_t>(result.atoms.size());
            if (local_by_rank.at(rank) != local)
                fail("atom lookup is not lexical");
            const std::uint64_t begin = names.alias_offsets[rank];
            const std::uint64_t end = names.alias_offsets[rank + 1u];
            result.atoms.push_back({rank, 0u, names.alias_raws[native_size(begin)]});
            result.alias_raws.insert(result.alias_raws.end(), names.alias_raws + native_size(begin),
                                     names.alias_raws + native_size(end));
            result.alias_offsets.push_back(result.alias_raws.size());
        }

        for (const auto &source : pairs)
        {
            const std::uint32_t first = local_by_rank.at(source.first);
            const std::uint32_t second = local_by_rank.at(source.second);
            if (first == second)
                continue;
            result.pair_factors.push_back(
                {first, second, source.topology, source.nontrivial, 0u, 0u});
        }
        std::sort(result.pair_factors.begin(), result.pair_factors.end(),
                  [](const PairFactorRecord &left, const PairFactorRecord &right)
                  {
                      return std::tie(left.first_atom, left.second_atom) <
                             std::tie(right.first_atom, right.second_atom);
                  });
        std::size_t pair_out = 0;
        for (const PairFactorRecord &pair : result.pair_factors)
        {
            if (pair_out != 0u &&
                result.pair_factors[pair_out - 1u].first_atom == pair.first_atom &&
                result.pair_factors[pair_out - 1u].second_atom == pair.second_atom)
            {
                auto &previous = result.pair_factors[pair_out - 1u];
                previous.topology_mask =
                    static_cast<std::uint8_t>(previous.topology_mask | pair.topology_mask);
                previous.nontrivial_mask =
                    static_cast<std::uint8_t>(previous.nontrivial_mask | pair.nontrivial_mask);
            }
            else
            {
                result.pair_factors[pair_out++] = pair;
            }
        }
        result.pair_factors.resize(pair_out);

        std::vector<FinalClique> final_cliques;
        final_cliques.reserve(cliques.size());
        for (auto &source : cliques)
        {
            FinalClique target;
            target.topology = source.topology;
            target.nontrivial = source.nontrivial;
            target.endpoints.reserve(source.endpoints.size());
            for (std::uint32_t rank : source.endpoints)
            {
                const std::uint32_t atom = local_by_rank.at(rank);
                target.endpoints.push_back(atom);
            }
            target.exceptions = std::move(source.exceptions);
            final_cliques.push_back(std::move(target));
        }
        std::sort(final_cliques.begin(), final_cliques.end(), final_clique_less);
        std::vector<FinalClique> reduced_cliques;
        for (std::size_t begin = 0; begin != final_cliques.size();)
        {
            std::size_t end = begin + 1u;
            while (end != final_cliques.size() &&
                   final_cliques[begin].endpoints == final_cliques[end].endpoints)
                ++end;
            reduced_cliques.push_back(merge_clique_group(final_cliques, begin, end));
            begin = end;
        }
        for (FinalClique &clique : reduced_cliques)
        {
            CliqueFactorRecord header;
            header.endpoints_begin = result.clique_endpoints.size();
            header.exceptions_begin = result.clique_exceptions.size();
            header.endpoints_count = static_cast<std::uint32_t>(clique.endpoints.size());
            header.exceptions_count = static_cast<std::uint32_t>(clique.exceptions.size());
            header.topology_mask = clique.topology;
            header.nontrivial_mask = clique.nontrivial;
            result.clique_endpoints.insert(result.clique_endpoints.end(), clique.endpoints.begin(),
                                           clique.endpoints.end());
            result.clique_exceptions.insert(result.clique_exceptions.end(),
                                            clique.exceptions.begin(), clique.exceptions.end());
            result.cliques.push_back(header);
        }

        for (const auto &relation : relations)
        {
            OrientedRelationRecord output;
            output.first_atom = local_by_rank.at(relation.key.first);
            output.second_atom = local_by_rank.at(relation.key.second);
            output.first_reverse = relation.key.first_reverse;
            output.second_reverse = relation.key.second_reverse;
            output.topology_mask = relation.topology;
            output.nontrivial_mask = relation.nontrivial;
            output.kind = relation.kind;
            if (relation.kind == OrientedRelationKind::directed_superbubble)
                output.flags = oriented_relation_ordered_flag;
            result.oriented_relations.push_back(output);
        }
        // oriented relations are checked later, across all parts of the index, by the code below
        return result;
    }

    void write_top_view_catalogue(spqr_partition_index::Writer &outer,
                                  std::vector<TopViewData> &&reduced_shards)
    {
        if (outer.finished())
            fail("outer writer is already finished");
        const auto &descriptors = outer.shards();
        if (reduced_shards.size() != descriptors.size())
            fail("TOPVIEW/native shard catalogue size mismatch");
        std::sort(reduced_shards.begin(), reduced_shards.end(),
                  [](const TopViewData &left, const TopViewData &right)
                  { return left.shard_index < right.shard_index; });
        if (!reduced_shards.empty())
        {
            const TopViewData &first = reduced_shards.front();
            for (const TopViewData &data : reduced_shards)
            {
                if (data.global_node_count != first.global_node_count ||
                    data.canonical_name_count != first.canonical_name_count ||
                    data.node_namespace_fingerprint != first.node_namespace_fingerprint ||
                    data.capabilities != first.capabilities)
                {
                    fail("TOPVIEW shards use mixed canonical namespaces");
                }
            }
        }

        struct GlobalRelation
        {
            SignedKey key{};
            OrientedRelationKind kind = OrientedRelationKind::directed_superbubble;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
            std::uint64_t shard = 0;
        };
        std::vector<GlobalRelation> relations;
        for (std::uint64_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            TopViewData &data = reduced_shards[native_size(shard)];
            if (data.shard_index != shard)
                fail("TOPVIEW shard catalogue is not contiguous");
            for (const OrientedRelationRecord &relation : data.oriented_relations)
            {
                if (relation.first_atom >= data.atoms.size() ||
                    relation.second_atom >= data.atoms.size())
                {
                    fail("temporary relation atom is out of range");
                }
                relations.push_back({{data.atoms[relation.first_atom].canonical_name_rank,
                                      data.atoms[relation.second_atom].canonical_name_rank,
                                      relation.first_reverse, relation.second_reverse},
                                     relation.kind,
                                     relation.topology_mask,
                                     relation.nontrivial_mask,
                                     shard});
            }
            data.oriented_relations.clear();
            data.oriented_rc_order.clear();
        }
        std::sort(relations.begin(), relations.end(),
                  [](const GlobalRelation &left, const GlobalRelation &right)
                  {
                      const SignedKey left_group = canonical_rc(left.key);
                      const SignedKey right_group = canonical_rc(right.key);
                      return std::tie(left_group.first, left_group.first_reverse, left_group.second,
                                      left_group.second_reverse, left.key.first,
                                      left.key.first_reverse, left.key.second,
                                      left.key.second_reverse, left.kind, left.shard) <
                             std::tie(right_group.first, right_group.first_reverse,
                                      right_group.second, right_group.second_reverse,
                                      right.key.first, right.key.first_reverse, right.key.second,
                                      right.key.second_reverse, right.kind, right.shard);
                  });
        const auto local_atom = [](const TopViewData &data, std::uint32_t rank)
        {
            const auto found = std::lower_bound(data.atoms.begin(), data.atoms.end(), rank,
                                                [](const AtomRecord &atom, std::uint32_t value)
                                                { return atom.canonical_name_rank < value; });
            if (found == data.atoms.end() || found->canonical_name_rank != rank)
            {
                fail("relation owner does not contain its endpoint atom");
            }
            return static_cast<std::uint32_t>(found - data.atoms.begin());
        };
        for (std::size_t begin = 0u; begin != relations.size();)
        {
            const SignedKey group_key = canonical_rc(relations[begin].key);
            const SignedKey reverse_key = reverse_complement(group_key);
            std::size_t end = begin + 1u;
            while (end != relations.size() && canonical_rc(relations[end].key) == group_key)
                ++end;
            bool has_ub = false;
            bool has_first = false;
            bool has_reverse = false;
            std::uint8_t ub_topology = 0u;
            std::uint8_t ub_nontrivial = 0u;
            std::uint8_t first_topology = 0u;
            std::uint8_t first_nontrivial = 0u;
            std::uint8_t reverse_topology = 0u;
            std::uint8_t reverse_nontrivial = 0u;
            std::uint64_t owner = invalid_u64;
            for (std::size_t i = begin; i != end; ++i)
            {
                const GlobalRelation &relation = relations[i];
                owner = std::min(owner, relation.shard);
                if (relation.kind == OrientedRelationKind::signed_ultrabubble)
                {
                    if (!(relation.key == group_key))
                    {
                        fail("signed ultrabubble is not RC-canonical");
                    }
                    has_ub = true;
                    ub_topology = static_cast<std::uint8_t>(ub_topology | relation.topology);
                    ub_nontrivial = static_cast<std::uint8_t>(ub_nontrivial | relation.nontrivial);
                }
                else if (relation.key == group_key)
                {
                    // if K equals its reverse, it is one item, not a pair with itself
                    has_first = true;
                    first_topology = static_cast<std::uint8_t>(first_topology | relation.topology);
                    first_nontrivial =
                        static_cast<std::uint8_t>(first_nontrivial | relation.nontrivial);
                }
                else if (relation.key == reverse_key)
                {
                    has_reverse = true;
                    reverse_topology =
                        static_cast<std::uint8_t>(reverse_topology | relation.topology);
                    reverse_nontrivial =
                        static_cast<std::uint8_t>(reverse_nontrivial | relation.nontrivial);
                }
                else
                {
                    fail("relation does not belong to its RC group");
                }
            }
            const auto emit = [&](const SignedKey &key, OrientedRelationKind kind,
                                  std::uint8_t topology, std::uint8_t nontrivial)
            {
                TopViewData &target = reduced_shards[native_size(owner)];
                OrientedRelationRecord output;
                output.first_atom = local_atom(target, key.first);
                output.second_atom = local_atom(target, key.second);
                output.first_reverse = key.first_reverse;
                output.second_reverse = key.second_reverse;
                output.kind = kind;
                output.topology_mask = topology;
                output.nontrivial_mask = nontrivial;
                if (kind == OrientedRelationKind::directed_superbubble)
                    output.flags = oriented_relation_ordered_flag;
                target.oriented_relations.push_back(output);
            };
            constexpr std::uint8_t ub_bits =
                static_cast<std::uint8_t>(predicate_snarl | predicate_ultrabubble);
            constexpr std::uint8_t paired_bits = static_cast<std::uint8_t>(
                predicate_snarl | predicate_superbubble | predicate_ultrabubble);
            if (has_first && has_reverse)
            {
                std::uint8_t nontrivial = ub_nontrivial;
                if (first_nontrivial != 0u || reverse_nontrivial != 0u)
                {
                    nontrivial = static_cast<std::uint8_t>(nontrivial | paired_bits);
                }
                emit(group_key, OrientedRelationKind::signed_ultrabubble,
                     static_cast<std::uint8_t>(ub_topology | first_topology | reverse_topology |
                                               paired_bits),
                     nontrivial);
            }
            else if (has_ub)
            {
                // A superbubble on K merges with others by key. One on the reverse complement of K
                // stays a second entry in the group
                emit(
                    group_key, OrientedRelationKind::signed_ultrabubble,
                    static_cast<std::uint8_t>(ub_topology | ub_bits |
                                              (has_first ? first_topology : 0u)),
                    static_cast<std::uint8_t>(ub_nontrivial | (has_first ? first_nontrivial : 0u)));
                if (has_reverse)
                {
                    emit(reverse_key, OrientedRelationKind::directed_superbubble, reverse_topology,
                         reverse_nontrivial);
                }
            }
            else if (has_first)
            {
                emit(group_key, OrientedRelationKind::directed_superbubble, first_topology,
                     first_nontrivial);
            }
            else if (has_reverse)
            {
                emit(reverse_key, OrientedRelationKind::directed_superbubble, reverse_topology,
                     reverse_nontrivial);
            }
            else
            {
                fail("empty oriented relation group");
            }
            begin = end;
        }
        std::uint64_t pair_prefix = 0u;
        std::uint64_t clique_prefix = 0u;
        std::uint64_t relation_prefix = 0u;
        for (std::uint64_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            TopViewData &data = reduced_shards[native_size(shard)];
            const ShardDescriptor &descriptor = descriptors[native_size(shard)];
            if (descriptor.counts.nodes != data.shard_node_count || descriptor.size == 0u)
            {
                fail("logical/physical shard binding mismatch");
            }
            data.shard_offset = descriptor.offset;
            data.shard_size = descriptor.size;
            data.global_pair_begin = pair_prefix;
            data.global_clique_begin = clique_prefix;
            data.global_relation_begin = relation_prefix;
            pair_prefix =
                checked_add(pair_prefix, data.pair_factors.size(), "global pair prefix overflow");
            clique_prefix =
                checked_add(clique_prefix, data.cliques.size(), "global clique prefix overflow");
            relation_prefix = checked_add(relation_prefix, data.oriented_relations.size(),
                                          "global relation prefix overflow");
            std::sort(data.oriented_relations.begin(), data.oriented_relations.end(),
                      [&](const OrientedRelationRecord &left, const OrientedRelationRecord &right)
                      { return oriented_relation_semantic_less(data, left, right); });
            data.oriented_rc_order.resize(data.oriented_relations.size());
            std::iota(data.oriented_rc_order.begin(), data.oriented_rc_order.end(),
                      std::uint64_t{0});
            std::sort(data.oriented_rc_order.begin(), data.oriented_rc_order.end(),
                      [&](std::uint64_t left, std::uint64_t right)
                      {
                          return oriented_relation_group_less(
                              data, data.oriented_relations[native_size(left)],
                              data.oriented_relations[native_size(right)]);
                      });
            validate_top_view_data(data);
        }
        for (const TopViewData &data : reduced_shards)
        {
            outer.add_section(top_view_section_type,
                              [&](std::ostream &out) { write_top_view(out, data); });
        }
    }

}

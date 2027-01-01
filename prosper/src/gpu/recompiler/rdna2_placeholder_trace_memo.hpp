// What PlaceholderOriginTrace::before has already found out about one program.
//
// A trace walks from a read back to everything that can reach it, and the emitter asks for thousands
// of them: a V_MOVRELS asks once for every register it could select. In a program with a hundred
// indexed registers they all cross the same instructions, and walking each on its own took 81 seconds
// for one Demon's Souls program. So a definition's roots are kept once found.
//
// Definitions reach each other in loops. All definitions of one cycle have the same roots, so the
// walk finds strongly connected components and gives each its answer when it is complete.
//
// The emitter learns about an instruction when it emits it, which can change what the walk found
// there. The memo keeps what it was told for every instruction it passed; when one of those facts is
// different it forgets the definitions made there and whatever is made of them. Starting over instead
// took half a minute for a ray-tracing program of 18,000 dwords.
#pragma once
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

namespace prosper::gpu::detail {

class PlaceholderTraceMemo {
public:
    using Lanes = PlaceholderOriginTrace::Lanes;
    using SharedRoots = std::shared_ptr<const PlaceholderRoots>;

    PlaceholderTraceMemo(const PlaceholderOriginProgram* owner, const PlaceholderTraceShape* shape)
        : owner_(owner), shape_(shape) {}
    // A copied program carries this pointer along, and the copy may be configured differently. A new
    // shape means that this one was.
    bool belongs_to(const PlaceholderOriginProgram& program,
                    const PlaceholderTraceShape* shape) const {
        return owner_ == &program && shape_ == shape;
    }

    // Forgets everything if a fact it rests on has changed since.
    void refresh(const PlaceholderOriginTrace&);

    // The roots of what `word` holds before instruction `index`, without the root that says there are
    // none. Null when the walk passed more than `budget` new definitions.
    SharedRoots roots_before(const PlaceholderOriginTrace&, uint32_t index, PlaceholderWord, Lanes,
                             uint32_t budget);

    // Definitions walked so far, over the life of the memo; for tests.
    size_t walked() const { return walked_; }

private:
    // What the emitter has said about one instruction.
    struct Told {
        bool native_input = false, first_lane = false;
        std::optional<bool> memory, resource;
        std::set<int> relative, image;
        bool operator==(const Told&) const = default;
    };
    struct Definition {
        std::vector<uint32_t> from;   // definitions it is made of
        PlaceholderRoots own;
        uint32_t order = 0, low = 0;   // 0: not visited
        SharedRoots roots;   // null until its component is complete
        std::vector<uint32_t> users;   // definitions made of this one, some of them no longer
    };
    struct Step {   // where one definition's inputs come from
        PlaceholderRoots own;
        std::vector<uint32_t> from;
        bool told = false;   // by what the emitter said, or did not say yet
    };
    struct Heard {
        Told facts;
        std::unordered_map<uint32_t, Step> made;   // the definitions made with these facts
    };

    static Told told(const PlaceholderOriginProgram&, uint32_t pc);
    uint32_t id(uint32_t at, bool block, PlaceholderWord, Lanes);
    // `search` for what instruction `index` reads.
    void ask(const PlaceholderOriginTrace& trace, Step& step, uint32_t index, PlaceholderWord word,
             Lanes lanes);
    // Adds the definitions of `word` that reach the point before `index` of `block`.
    void search(const PlaceholderOriginTrace&, Step&, uint32_t block, uint32_t index,
                PlaceholderWord, Lanes);
    Step expand(const PlaceholderOriginTrace&, uint32_t definition);
    bool solve(const PlaceholderOriginTrace&, uint32_t definition, uint32_t budget);
    void complete(uint32_t first, std::vector<uint32_t>& open);
    SharedRoots merge(PlaceholderRoots own, const std::vector<SharedRoots>& inputs) const;
    void clear();
    void forget(std::vector<uint32_t> definitions);   // and all that is made of them
    // Whether inputs that both have, or that have no roots, are all that tells two steps apart. A
    // definition's roots are what every definition it can be traced to has of its own, so they and the
    // roots of all that is made of it are then the same.
    bool same_roots(const Step&, const Step&) const;

    struct Place {
        uint32_t at;
        bool block;   // everything up to the end of block `at`, else the writer at `at`
        PlaceholderWord word;
        Lanes lanes;
    };
    const PlaceholderOriginProgram* owner_;
    const PlaceholderTraceShape* shape_;
    uint64_t epoch_ = 0;
    size_t changes_ = 0;   // how many of the observations' changes are in here
    std::set<int> special_words_;
    std::unordered_map<uint32_t, Heard> told_;   // by pc
    std::unordered_map<uint64_t, uint32_t> ids_;
    std::vector<Place> places_;
    std::vector<Definition> definitions_;
    uint32_t order_ = 0;
    size_t walked_ = 0;
    SharedRoots none_ = std::make_shared<const PlaceholderRoots>();
};

}   // namespace prosper::gpu::detail

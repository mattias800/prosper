// mapping_class_posix.cpp -- non-Windows backend of mapping_class.hpp. Compiled everywhere except
// Windows. These platforms have the real page-protection write watch, so the private/section split
// the census exists to measure does not arise and every address is `Other`.
#include "host/platform/mapping_class.hpp"

namespace prosper::host {

MappingClass classify_host_mapping(uint64_t /*address*/) { return MappingClass::Other; }
bool address_span_at(uint64_t /*address*/, AddressSpan& /*span*/) {
    return false;
}

bool address_span_by_pages(uint64_t /*address*/, AddressSpan& /*span*/) {
    return false;
}

bool host_mapping_classification_informative() { return false; }

}  // namespace prosper::host

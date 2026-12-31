// What a worker and its supervisor send each other, as bytes: a frame, and a
// backend's inventory.  include/common/run_workers.h lists the frames, and
// FrameReader, which takes them apart, is in run_workers_internal.h.

#include <common/inventory.h>
#include <common/json.h>
#include <common/json_writer.h>
#include <common/run_document.h>

#include <sstream>
#include <utility>

#include "run_workers_internal.h"

namespace xpupeak {

// ── Frames ─────────────────────────────────────────────────────────────────

// `<kind> <length>\n`, then the payload.  Built whole and written under the
// channel's lock, so no other thread's frame lands inside it.
std::string frameOf(char kind, const std::string &payload)
{
    std::string f;
    f.reserve(payload.size() + 24);
    f += kind;
    f += ' ';
    f += std::to_string(payload.size());
    f += '\n';
    f += payload;
    return f;
}

// ── The inventory on the wire ──────────────────────────────────────────────
//
// Every field of a backend's listing, the raw identity included: linking
// needs it, and it goes no further than the supervisor, which makes its
// tokens under its own key.  Never written to a file, so nothing is scrubbed
// and nothing is left out; the device is not yet linked, so it has no
// processor.

std::string inventoryToWire(const BackendInventory &inv)
{
    std::ostringstream os;
    JsonWriter w(os, /*compact=*/true);
    w.beginObject();
    w.boolean("available", inv.available);
    if (inv.status != BackendStatus::COUNT) w.str("status", toString(inv.status));
    w.str("reason", inv.unavailableReason);
    w.beginArray("warnings");
    for (const std::string &s : inv.warnings) w.rawString(s);
    w.endArray();
    w.beginArray("notes");
    for (const std::string &s : inv.notes) w.rawString(s);
    w.endArray();
    w.beginArray("devices");
    for (const InventoryDevice &d : inv.devices)
    {
        w.beginObject();
        w.str("name", d.name);
        w.str("platform", d.platform);
        w.integer("platform_index", d.platformIndex);
        w.integer("index", d.index);
        w.str("type", deviceTypeString(d.type));
        w.raw("facts", factsToJson(d.facts));
        w.raw("software", softwareToJson(d.software));
        w.beginArray("properties");
        for (const DeviceProp &p : d.properties)
        {
            w.beginObject();
            w.str("key", p.key);
            w.str("value", p.value);
            w.endObject();
        }
        w.endArray();
        const DeviceIdentity &id = d.identity;
        w.beginObject("identity");
        w.str("uuid", id.uuid);
        w.str("luid", id.luid);
        w.str("pci_bus", id.pciBus);
        w.str("registry", id.registryId);
        w.boolean("host", id.host);
        w.boolean("soc_npu", id.socNpu);
        w.boolean("soc_gpu", id.socGpu);
        w.boolean("default_gpu", id.defaultGpu);
        w.boolean("soc_accelerator", id.socAccelerator);
        w.endObject();
        w.str("ext", d.ext);
        w.endObject();
    }
    w.endArray();
    w.endObject();
    return os.str();
}

bool inventoryFromWire(const std::string &payload, BackendInventory &inv)
{
    const JsonValue v = jsonParse(payload);
    if (!v.isObject())
        return false;
    inv.available         = v.flag("available");
    inv.unavailableReason = v.str("reason");
    BackendStatus status;
    if (fromString(v.str("status"), status)) inv.status = status;
    if (const JsonValue *a = v.find("warnings"))
        for (const JsonValue &x : a->items()) inv.warnings.push_back(x.asString());
    if (const JsonValue *a = v.find("notes"))
        for (const JsonValue &x : a->items()) inv.notes.push_back(x.asString());
    if (const JsonValue *a = v.find("devices"))
        for (const JsonValue &x : a->items())
        {
            InventoryDevice d;
            d.name          = x.str("name");
            d.platform      = x.str("platform");
            d.platformIndex = static_cast<int>(x.num("platform_index", -1));
            d.index         = static_cast<int>(x.num("index", -1));
            d.type          = deviceTypeFromString(x.str("type"));
            if (const JsonValue *f = x.find("facts"))
                factsFromJson(*f, d.facts);
            if (const JsonValue *s = x.find("software"))
                softwareFromJson(*s, d.software);
            if (const JsonValue *ps = x.find("properties"))
                for (const JsonValue &p : ps->items())
                    d.properties.push_back({p.str("key"), p.str("value")});
            if (const JsonValue *id = x.find("identity"))
            {
                d.identity.uuid           = id->str("uuid");
                d.identity.luid           = id->str("luid");
                d.identity.pciBus         = id->str("pci_bus");
                d.identity.registryId     = id->str("registry");
                d.identity.host           = id->flag("host");
                d.identity.socNpu         = id->flag("soc_npu");
                d.identity.socGpu         = id->flag("soc_gpu");
                d.identity.defaultGpu     = id->flag("default_gpu");
                d.identity.socAccelerator = id->flag("soc_accelerator");
            }
            d.ext = x.str("ext");
            inv.devices.push_back(std::move(d));
        }
    return true;
}

} // namespace xpupeak

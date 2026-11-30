// Training tab: the task editor (included by gui.cpp inside its anonymous namespace, so it uses the same widgets).
//
// Every section of a format-2 task file, edited in place on Training::doc(): what the robot is asked to do
// (commands), the rewards, the end conditions (success / failure), the scene's objects, how the policy drives the
// robot (actions), what it senses (observations), randomization, the curriculum, simulation accuracy and learning.
// The forms are built from the building-block catalogue (tools/train/catalog.py): a block added to the Python
// library appears here with its settings, explanations and defaults, with no UI code of its own. Settings that refer
// to the robot (a part, a joint group, a body, an object, a command) are lists filled by the last check of the task
// (built in the background a moment after each change); a check's error is shown on the term it names.

using ejson = nlohmann::ordered_json;

struct EdCtx {
    train::Training& tr;
    App& app;
    const ejson& cat;    // the catalogue (null until it is read)
    const ejson& names;  // the last check's names (null before)
    std::string error;   // the last check's error ("" when it passed)
    bool locked = false; // training: the task's structure is fixed; reward weights stay live
    bool changed = false;
};

// UI captures: BRT_EDITOR_OPEN=all opens every sub-section, =terms also each section's first term.
int edOpenAll() {
    static const char* v = std::getenv("BRT_EDITOR_OPEN");
    return !v ? 0 : std::string(v) == "terms" ? 2 : 1;
}
bool edSub(const char* label, bool open = false) {
    static const char* only = std::getenv("BRT_EDITOR_ONLY");  // (UI captures: only this sub-section open)
    if (only) open = strstr(label, only) != nullptr;
    return subHeader(label, open || (!only && edOpenAll()) ? ImGuiTreeNodeFlags_DefaultOpen : 0);
}

const ejson& edNull() {
    static const ejson n;
    return n;
}

double edRound(double v) {
    char b[32];
    snprintf(b, sizeof(b), "%.6g", v);
    return atof(b);
}

// A setting's name as a label ("hold_s" -> "Hold for (s)").
std::string edLabel(const std::string& n) {
    static const std::unordered_map<std::string, const char*> L = {
        {"hold_s", "Hold for (s)"}, {"resample_s", "New target every (s)"}, {"lin_vel_x", "Forward speed (m/s)"},
        {"lin_vel_y", "Sideways speed (m/s)"}, {"ang_vel_z", "Turning speed (rad/s)"}, {"zero_prob", "Standing share"},
        {"min_speed", "Slowest speed (m/s)"}, {"interval_s", "Every (s)"}, {"kp", "Stiffness (kp)"}, {"kd", "Damping (kd)"},
        {"kv", "Speed gain (kv)"}, {"max_deg", "Max tilt (deg)"}, {"target_s", "Air time target (s)"},
        {"min_command", "Above command"}, {"soft_fraction", "Soft limit share"}, {"min_height", "Min height (m)"},
        {"min_episodes", "Episodes per check"}, {"init_std", "Starting exploration"}, {"steps_per_env", "Steps per robot"},
        {"mini_batches", "Mini-batches"}, {"desired_kl", "Target change (KL)"}, {"max_grad_norm", "Max gradient"},
        {"lam", "GAE lambda"}, {"gamma", "Discount (gamma)"}, {"entropy", "Exploration bonus"},
        {"learning_rate", "Learning rate"}, {"envs", "Robots (default)"}, {"actor", "Policy network"},
        {"critic", "Critic network"}, {"pos", "Position (x, y)"}, {"yaw", "Turn (deg)"}, {"x", "x range (m)"},
        {"y", "y range (m)"}, {"z", "z range (m)"}, {"when", "Step when"}, {"above", "Measure above"},
        {"setting", "Setting"}, {"success", "Success (the goal)"}, {"against", "Against"}};
    auto it = L.find(n);
    if (it != L.end()) return it->second;
    std::string s = n;
    for (char& ch : s)
        if (ch == '_') ch = ' ';
    if (!s.empty()) s[0] = (char)toupper((unsigned char)s[0]);
    return s;
}

std::vector<std::string> edList(const EdCtx& c, const std::string& kind) {
    std::vector<std::string> out;
    auto add = [&](const char* k) {
        if (c.names.is_object() && c.names.contains(k))
            for (const auto& v : c.names[k])
                if (v.is_string() && std::find(out.begin(), out.end(), v.get<std::string>()) == out.end()) out.push_back(v.get<std::string>());
    };
    if (kind == "part") add("parts");
    else if (kind == "object") add("objects");
    else if (kind == "body") add("parts"), add("bodies");
    else if (kind == "group") add("groups");
    else if (kind == "command") add("commands");
    return out;
}

// A string setting picked from a list (an empty list: typed instead). optional: "(default)" removes the setting.
bool edCombo(const char* label, std::string& v, const std::vector<std::string>& items, bool optional, const char* none) {
    if (items.empty()) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", v.c_str());
        bool r = ui::row(label, [&](const char* id) { return ImGui::InputText(id, buf, sizeof(buf)); });
        if (r) v = buf;
        return r;
    }
    return ui::row(label, [&](const char* id) {
        bool ch = false;
        if (ImGui::BeginCombo(id, v.empty() ? none : v.c_str())) {
            if (optional && ImGui::Selectable(none, v.empty())) v.clear(), ch = true;
            for (const std::string& s : items)
                if (ImGui::Selectable(s.c_str(), s == v)) v = s, ch = true;
            ImGui::EndCombo();
        }
        return ch;
    });
}

// Numeric paths of the task a curriculum can change (objects.cube.size.2, rewards.x.weight, episode_s...).
void edNumericPaths(const ejson& j, const std::string& prefix, std::vector<std::string>& out, int depth = 0) {
    if (depth > 4) return;
    if (j.is_number() && !prefix.empty()) out.push_back(prefix);
    else if (j.is_object()) {
        for (auto& [k, v] : j.items())
            if (k != "type" && k != "comment" && k != "model_variants") edNumericPaths(v, prefix.empty() ? k : prefix + "." + k, out, depth + 1);
    } else if (j.is_array() && j.size() <= 4) {
        for (size_t i = 0; i < j.size(); i++) edNumericPaths(j[i], prefix + "." + std::to_string(i), out, depth + 1);
    }
}

// One setting from its description (catalogue entry: name, kind, default, required, doc, options). cfg is the
// term's settings: a setting left out shows its default (label dimmed); right-click resets it to the default.
bool edParam(EdCtx& c, const ejson& def, ejson& cfg, const char* labelOverride = nullptr) {
    std::string name = def.value("name", std::string());
    std::string kind = def.value("kind", std::string("text"));
    const ejson& dflt = def.contains("default") ? def["default"] : edNull();
    bool required = def.value("required", false);
    bool has = cfg.is_object() && cfg.contains(name);
    const ejson& val = has ? cfg[name] : dflt;
    std::string label = labelOverride ? labelOverride : edLabel(name);
    bool missing = required && !has;
    bool ch = false;
    ejson nv;
    ImGui::PushID(name.c_str());
    if (!has) ImGui::PushStyleColor(ImGuiCol_Text, missing ? ImVec4(1.0f, 0.6f, 0.45f, 1) : ImVec4(0.72f, 0.72f, 0.72f, 1));
    auto num = [](const ejson& v, float d) { return v.is_number() ? v.get<float>() : d; };
    if (kind == "number") {
        float v = num(val, 0.0f);
        float sp = std::max(std::fabs(v) * 0.01f, 0.0005f);
        const char* fmt = v != 0.0f && std::fabs(v) < 0.001f ? "%.2e" : "%.4g";
        if (ui::DragFloat(label.c_str(), &v, sp, 0.0f, 0.0f, fmt)) nv = edRound(v), ch = true;
    } else if (kind == "int") {
        int v = val.is_number() ? val.get<int>() : 0;
        if (ui::row(label.c_str(), [&](const char* id) { return ImGui::DragInt(id, &v, 1.0f, 0, 1000000); })) nv = v, ch = true;
    } else if (kind == "bool") {
        bool v = val.is_boolean() && val.get<bool>();
        if (ui::Checkbox(label.c_str(), &v)) nv = v, ch = true;
    } else if (kind == "range" || kind == "vec2" || kind == "vec3" || kind == "color") {
        int n = kind == "vec3" || kind == "color" ? 3 : 2;
        float v[3] = {0, 0, 0};
        if (val.is_array())
            for (int i = 0; i < n && i < (int)val.size(); i++) v[i] = num(val[i], 0.0f);
        else if (val.is_number())
            v[0] = -val.get<float>(), v[1] = val.get<float>();  // (a single number range: +-)
        float sp = std::max(std::max(std::fabs(v[0]), std::fabs(v[1])) * 0.01f, 0.001f);
        bool r = kind == "color" ? ui::ColorEdit3(label.c_str(), v)
                 : n == 3      ? ui::DragFloat3(label.c_str(), v, sp, 0.0f, 0.0f, "%.3g")
                               : ui::DragFloat2(label.c_str(), v, sp, 0.0f, 0.0f, "%.3g");
        if (r) {
            nv = ejson::array();
            for (int i = 0; i < n; i++) nv.push_back(edRound(v[i]));
            ch = true;
        }
    } else if (kind == "enum" || kind == "part" || kind == "object" || kind == "body" || kind == "group" || kind == "command" ||
               kind == "measure" || kind == "setting") {
        std::vector<std::string> items;
        if (def.contains("options"))
            for (const auto& o : def["options"]) items.push_back(o.get<std::string>());
        else if (kind == "measure") {
            items = {"success", "survival", "episode_length"};
            if (c.tr.doc().contains("rewards"))
                for (auto& [k, v] : c.tr.doc()["rewards"].items())
                    if (v.is_object()) items.push_back("reward:" + k);
        } else if (kind == "setting") {
            for (const char* sec : {"objects", "commands", "rewards", "terminations", "events"})
                if (c.tr.doc().contains(sec)) edNumericPaths(c.tr.doc()[sec], sec, items);
            items.push_back("episode_s");
        } else
            items = edList(c, kind);
        std::string v = val.is_string() ? val.get<std::string>() : "";
        bool optional = !required && dflt.is_null();
        if (edCombo(label.c_str(), v, items, optional, optional ? "(default)" : "(choose)")) {
            nv = v.empty() ? ejson() : ejson(v);
            ch = true;
        }
    } else if (kind == "text" && (val.is_string() || val.is_null())) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", val.is_string() ? val.get<std::string>().c_str() : "");
        if (ui::row(label.c_str(), [&](const char* id) { return ImGui::InputText(id, buf, sizeof(buf)); })) {
            nv = buf[0] ? ejson(std::string(buf)) : ejson();
            ch = true;
        }
    } else {  // lists, layer sizes, anything else: as JSON text (applied while it parses)
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", val.is_null() ? "" : val.dump().c_str());
        if (ui::row(label.c_str(), [&](const char* id) { return ImGui::InputText(id, buf, sizeof(buf)); })) {
            if (!buf[0]) nv = ejson(), ch = true;
            else {
                ejson p = ejson::parse(buf, nullptr, false);
                if (!p.is_discarded()) nv = p, ch = true;
                else if (kind == "text") nv = std::string(buf), ch = true;
            }
        }
    }
    if (!has) ImGui::PopStyleColor();
    std::string tip = def.value("doc", std::string());
    if (!dflt.is_null()) tip += (tip.empty() ? "" : "\n") + std::string("Default: ") + dflt.dump();
    if (missing) tip += "\nRequired: choose a value.";
    if (!tip.empty()) helpMarker(tip.c_str());
    if (has && !required && ImGui::BeginPopupContextItem("##reset")) {
        if (ImGui::MenuItem("Reset to default")) cfg.erase(name), c.changed = true;
        ImGui::EndPopup();
    }
    ImGui::PopID();
    if (ch) {
        if (nv.is_null()) {
            if (cfg.is_object()) cfg.erase(name);
        } else
            cfg[name] = nv;
        c.changed = true;
    }
    return ch;
}

const ejson* edBlock(const EdCtx& c, const char* kind, const std::string& type) {
    if (!c.cat.is_object()) return nullptr;
    if (c.cat.contains("kinds") && c.cat["kinds"].contains(kind))
        for (const auto& b : c.cat["kinds"][kind])
            if (b.value("name", "") == type) return &b;
    if (c.cat.contains("custom"))
        for (const auto& b : c.cat["custom"])
            if (b.value("name", "") == type) return &b;
    return nullptr;
}

std::string edUniqueKey(const ejson& sec, std::string base) {
    if (!sec.is_object() || !sec.contains(base)) return base;
    for (int i = 2;; i++)
        if (!sec.contains(base + "_" + std::to_string(i))) return base + "_" + std::to_string(i);
}

// The check's error, when it names this term ("reward 'feet' ...").
std::string edTermError(const EdCtx& c, const char* kind, const std::string& key) {
    if (c.error.empty()) return {};
    if (c.error.find(std::string(kind) + " '" + key + "'") != std::string::npos ||
        c.error.find("'" + key + "'") != std::string::npos)
        return c.error;
    return {};
}

// A section's terms ({key: {"type": block, settings}}): a row each (rewards: the weight, live while training),
// opened for the block's settings; add / remove / rename. kind: the catalogue's kind (reward, termination...).
void edTerms(EdCtx& c, ejson& sec, const char* kind, const char* addLabel, const char* empty) {
    if (!sec.is_object()) sec = ejson::object();
    ImGui::PushID(addLabel);  // (two lists of one kind, e.g. the policy's and the critic's senses, keep apart)
    std::vector<std::string> keys;
    for (auto& [k, v] : sec.items())
        if (v.is_object()) keys.push_back(k);
    if (keys.empty()) ImGui::TextDisabled("%s", empty);
    std::string removeKey, renameFrom, renameTo;
    bool isReward = !strcmp(kind, "reward");
    for (const std::string& key : keys) {
        ejson& cfg = sec[key];
        std::string type = cfg.value("type", key);
        const ejson* blk = edBlock(c, kind, type);
        ImGui::PushID(key.c_str());
        std::string err = edTermError(c, kind, key);
        float right = ImGui::GetFrameHeight();
        ImGui::BeginDisabled(c.locked && !isReward);
        if (!err.empty()) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.55f, 0.45f, 1));
        if (edOpenAll() == 2 && key == keys.front()) ImGui::SetNextItemOpen(true, ImGuiCond_Appearing);
        bool open = ImGui::TreeNodeEx("##term", ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_SpanAvailWidth, "%s", key.c_str());
        if (!err.empty()) ImGui::PopStyleColor();
        if (blk && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
            ImGui::Text("%s  (%s)", key.c_str(), type.c_str());
            ImGui::TextDisabled("%s", blk->value("doc", "").c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        float x0 = ImGui::GetCursorPosX();
        ImGui::SameLine(ui::labelWidth());
        float wfield = ImGui::GetContentRegionAvail().x - right - ImGui::GetStyle().ItemSpacing.x;
        if (isReward) {  // the weight, on the term's own line (tuned most)
            float w = cfg.contains("weight") && cfg["weight"].is_number() ? cfg["weight"].get<float>() : 0.0f;
            ImGui::SetNextItemWidth(wfield);
            float sp = std::max(std::fabs(w) * 0.01f, 0.0005f);
            ImGui::PushStyleColor(ImGuiCol_Text, w > 0 ? ImVec4(0.55f, 0.88f, 0.6f, 1) : w < 0 ? ImVec4(0.95f, 0.62f, 0.52f, 1)
                                                                                                : ImGui::GetStyleColorVec4(ImGuiCol_Text));
            if (ImGui::DragFloat("##w", &w, sp, 0.0f, 0.0f, std::fabs(w) < 0.001f && w != 0.0f ? "%+.2e" : "%+.4g")) {
                cfg["weight"] = edRound(w);
                c.changed = true;
                if (c.locked) c.tr.sendWeight(key, w);
            }
            ImGui::PopStyleColor();
            helpMarker(c.locked ? "Weight: changes the reward of the robots training now (the run keeps the last value)."
                                : "Weight: positive rewards this behaviour, negative penalizes it. Drag to change.");
        } else {
            std::string what = type == key ? "" : type;  // (the block, when the name is not already it)
            if (cfg.value("success", false)) what += what.empty() ? "success" : "   success";
            if (cfg.contains("hold_s")) what += " (hold " + ejson(cfg["hold_s"]).dump() + " s)";
            ImGui::TextDisabled("%s", what.c_str());
        }
        ImGui::SameLine(ImGui::GetContentRegionMax().x - right);
        ImGui::BeginDisabled(c.locked);
        if (iconButton("##del", ic::Delete, ImVec2(right, right), "Remove", true)) removeKey = key;
        ImGui::EndDisabled();
        (void)x0;
        if (!err.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.55f, 0.45f, 1));
            ImGui::TextWrapped("%s", err.c_str());
            ImGui::PopStyleColor();
        }
        if (open) {
            ImGui::BeginDisabled(c.locked);
            if (blk) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                ImGui::TextWrapped("%s: %s%s", type.c_str(), blk->value("doc", "").c_str(), blk->value("custom", false) ? " (the task's own code)" : "");
                ImGui::PopStyleColor();
                for (const auto& p : (*blk)["params"]) edParam(c, p, cfg);
            } else if (c.cat.is_object()) {
                ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.45f, 1), "Unknown block '%s'", type.c_str());
            } else {
                ImGui::TextDisabled("(reading the building blocks...)");
            }
            if (c.cat.is_object() && c.cat.contains("reserved") && c.cat["reserved"].contains(kind))
                for (const auto& p : c.cat["reserved"][kind])
                    if (p.value("name", "") != "weight") edParam(c, p, cfg);
            if (!strcmp(kind, "event") && blk && blk->value("custom", false)) {
                ejson def = {{"name", "mode"}, {"kind", "enum"}, {"options", {"startup", "reset", "interval"}}, {"required", true},
                             {"doc", "When it runs: startup (once per model variant), reset (each episode start), interval."}};
                edParam(c, def, cfg);
            }
            char nb[64];
            snprintf(nb, sizeof(nb), "%s", key.c_str());
            if (ui::row("Name", [&](const char* id) { return ImGui::InputText(id, nb, sizeof(nb), ImGuiInputTextFlags_EnterReturnsTrue); }) &&
                nb[0] && sec.is_object() && !sec.contains(nb))
                renameFrom = key, renameTo = nb;
            helpMarker("The term's name in the task (shown in the plots). Press Enter to rename.");
            ImGui::EndDisabled();
            ImGui::TreePop();
        }
        ImGui::EndDisabled();
        ImGui::PopID();
    }
    if (!removeKey.empty()) {
        sec.erase(removeKey);
        c.changed = true;
    }
    if (!renameFrom.empty()) {  // (same place in the file)
        ejson out = ejson::object();
        for (auto& [k, v] : sec.items()) out[k == renameFrom ? renameTo : k] = v;
        if (!out[renameTo].contains("type")) out[renameTo]["type"] = renameFrom;  // (the type defaulted to the old key)
        sec = out;
        c.changed = true;
    }
    // add: the blocks of this kind, each with what it does
    ImGui::BeginDisabled(c.locked || !c.cat.is_object());
    std::string pop = std::string("add##") + kind;
    if (ImGui::Button(addLabel, ImVec2(-FLT_MIN, 0))) ImGui::OpenPopup(pop.c_str());
    ImGui::EndDisabled();
    if (ImGui::BeginPopup(pop.c_str())) {
        auto offer = [&](const ejson& b) {
            std::string n = b.value("name", "");
            if (ImGui::Selectable(n.c_str())) {
                std::string key = edUniqueKey(sec, n);
                ejson cfg = {{"type", n}};
                for (const auto& p : b["params"])  // (required settings get their default or a first choice)
                    if (p.value("required", false)) {
                        std::vector<std::string> items = edList(c, p.value("kind", ""));
                        cfg[p["name"].get<std::string>()] = !p["default"].is_null() ? p["default"]
                                                            : !items.empty()        ? ejson(items.front())
                                                            : p.value("kind", "") == "number" ? ejson(0.1) : ejson("");
                    }
                if (isReward) cfg["weight"] = 1.0;
                if (!strcmp(kind, "event") && b.value("custom", false)) cfg["mode"] = "reset";
                sec[key] = cfg;
                c.changed = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
                ImGui::TextUnformatted(b.value("doc", "").c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
        };
        if (c.cat.contains("kinds") && c.cat["kinds"].contains(kind))
            for (const auto& b : c.cat["kinds"][kind]) offer(b);
        if (c.cat.contains("custom") && !c.cat["custom"].empty()) {
            ImGui::SeparatorText("The task's own code");
            for (const auto& b : c.cat["custom"]) offer(b);
        }
        ImGui::EndPopup();
    }
    ImGui::PopID();
}

// A section held in the task under `name` (created only when something is put in it).
template <typename F>
void edSection(EdCtx& c, const char* name, F&& body) {
    ejson& d = c.tr.doc();
    ejson sec = d.contains(name) && d[name].is_object() ? d[name] : ejson::object();
    bool before = c.changed;
    c.changed = false;
    body(sec);
    if (c.changed) d[name] = sec;
    c.changed |= before;
}

void edObjects(EdCtx& c) {
    edSection(c, "objects", [&](ejson& sec) {
        std::vector<std::string> keys;
        for (auto& [k, v] : sec.items())
            if (v.is_object()) keys.push_back(k);
        if (keys.empty()) ImGui::TextDisabled("No objects: add a box to climb, a ball to push...");
        std::string removeKey;
        ImGui::BeginDisabled(c.locked);
        for (const std::string& key : keys) {
            ejson& o = sec[key];
            ImGui::PushID(key.c_str());
            std::string shape = o.value("shape", std::string("box"));
            std::string err = edTermError(c, "object", key);
            bool open = ImGui::TreeNodeEx("##obj", ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_SpanAvailWidth, "%s", key.c_str());
            ImGui::SameLine(ui::labelWidth());
            ImGui::TextDisabled("%s%s", shape.c_str(), o.value("fixed", false) ? ", fixed" : "");
            float right = ImGui::GetFrameHeight();
            ImGui::SameLine(ImGui::GetContentRegionMax().x - right);
            if (iconButton("##del", ic::Delete, ImVec2(right, right), "Remove", true)) removeKey = key;
            if (!err.empty()) ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.45f, 1), "%s", err.c_str());
            if (open) {
                if (c.cat.contains("objects"))
                    for (const auto& p : c.cat["objects"]) {
                        if (p.contains("shapes")) {
                            bool fits = false;
                            for (const auto& s : p["shapes"]) fits |= s == shape;
                            if (!fits) continue;
                        }
                        if (p.value("name", "") == "mass" && o.value("fixed", false)) continue;
                        edParam(c, p, o);
                    }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
        if (!removeKey.empty()) sec.erase(removeKey), c.changed = true;
        if (ImGui::Button("+  Add object", ImVec2(-FLT_MIN, 0))) ImGui::OpenPopup("addobj");
        if (ImGui::BeginPopup("addobj")) {
            for (const char* s : {"box", "sphere", "cylinder", "capsule"})
                if (ImGui::Selectable(s)) {
                    std::string key = edUniqueKey(sec, s);
                    ejson o = {{"shape", s}, {"pos", {1.0, 0.0}}, {"fixed", !strcmp(s, "box")}};
                    if (!strcmp(s, "box")) o["size"] = {0.4, 0.4, 0.15};
                    else o["radius"] = 0.1;
                    if (!strcmp(s, "cylinder") || !strcmp(s, "capsule")) o["length"] = 0.2;
                    sec[key] = o;
                    c.changed = true;
                }
            ImGui::EndPopup();
        }
        ImGui::EndDisabled();
    });
}

void edCurriculum(EdCtx& c) {
    edSection(c, "curriculum", [&](ejson& sec) {
        std::vector<std::string> keys;
        for (auto& [k, v] : sec.items())
            if (v.is_object()) keys.push_back(k);
        if (keys.empty()) ImGui::TextDisabled("None: the task stays as it is while training.");
        std::string removeKey;
        ImGui::BeginDisabled(c.locked);
        for (const std::string& key : keys) {
            ejson& o = sec[key];
            ImGui::PushID(key.c_str());
            bool open = ImGui::TreeNodeEx("##cur", ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_SpanAvailWidth, "%s", key.c_str());
            ImGui::SameLine(ui::labelWidth());
            ImGui::TextDisabled("%s", o.value("setting", std::string("?")).c_str());
            float right = ImGui::GetFrameHeight();
            ImGui::SameLine(ImGui::GetContentRegionMax().x - right);
            if (iconButton("##del", ic::Delete, ImVec2(right, right), "Remove", true)) removeKey = key;
            std::string err = edTermError(c, "curriculum", key);
            if (!err.empty()) ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.45f, 1), "%s", err.c_str());
            if (open) {
                if (c.cat.contains("curriculum"))
                    for (const auto& p : c.cat["curriculum"]) edParam(c, p, o);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
        if (!removeKey.empty()) sec.erase(removeKey), c.changed = true;
        if (ImGui::Button("+  Add curriculum step", ImVec2(-FLT_MIN, 0))) {
            sec[edUniqueKey(sec, "harder")] = {{"setting", ""}, {"start", 0.0}, {"end", 1.0}, {"step", 0.1}, {"when", "success"},
                                               {"above", 0.8}, {"min_episodes", 200}};
            c.changed = true;
        }
        helpMarker("A setting that changes as the robots get good: e.g. a cube that grows each time 60 % of the episodes "
                   "succeed. Pick the setting, where it starts and ends, and what 'good' means.");
        ImGui::EndDisabled();
    });
}

void edAccuracy(EdCtx& c) {
    ejson& d = c.tr.doc();
    train::Training& tr = c.tr;
    ImGui::BeginDisabled(c.locked);
    float ep = d.contains("episode_s") && d["episode_s"].is_number() ? d["episode_s"].get<float>() : 20.0f;
    if (ui::DragFloat("Episode length", &ep, 0.1f, 1.0f, 600.0f, "%.1f s")) d["episode_s"] = edRound(ep), c.changed = true;
    helpMarker("How long each try lasts before the robot starts over (unless it succeeds or fails first).");
    float dt = d.contains("control") && d["control"].contains("dt") ? d["control"]["dt"].get<float>() : 0.02f;
    float hz = 1.0f / std::max(dt, 1e-4f);
    if (ui::SliderFloat("Control rate", &hz, 10.0f, 500.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic)) {
        d["control"]["dt"] = edRound(1.0 / hz);
        c.changed = true;
    }
    helpMarker("How often the policy decides (actions per second). Higher reacts faster (balancing) but each episode "
               "has more steps to learn from, and training is slower.");
    float physDt;
    if (tr.engineModel) {  // Electro's own physics settings: training uses the robot exactly as Electro simulates it
        PhysicsSettings& ps = c.app.physics.settings;
        float rate = 1.0f / ps.timestep;
        bool ch = ui::SliderFloat("Physics rate", &rate, 100.0f, 2000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);
        if (ch) ps.timestep = 1.0f / rate;
        helpMarker("Physics steps per simulated second. Higher: more accurate contacts and stiffer robots, slower "
                   "training. This is Electro's own setting (Scene > Simulation), used for training because 'Train "
                   "with Electro's physics' is on, and when the policy drives a robot here.");
        ch |= ui::SliderInt("Solver iterations", &ps.iterations, 4, 200);
        helpMarker("Constraint solver passes per physics step: more settles contacts and joints more exactly, at a cost.");
        if (ch) c.app.physics.changed();
        physDt = ps.timestep;
    } else {
        ejson& ph = d["physics"];
        if (!ph.is_object()) ph = ejson::object();
        float ts = ph.contains("timestep") ? ph["timestep"].get<float>() : 0.002f;
        float rate = 1.0f / ts;
        if (ui::SliderFloat("Physics rate", &rate, 100.0f, 2000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic))
            ph["timestep"] = edRound(1.0 / rate), c.changed = true;
        helpMarker("Physics steps per simulated second (the task's own setting: 'Train with Electro's physics' is off). "
                   "Higher: more accurate contacts, slower training.");
        int it = ph.contains("iterations") ? ph["iterations"].get<int>() : 100;
        if (ui::SliderInt("Solver iterations", &it, 4, 200)) ph["iterations"] = it, c.changed = true;
        physDt = 1.0f / rate;
        if (ph.empty()) d.erase("physics");
    }
    int per = std::max(1, (int)std::lround((1.0f / hz) / physDt));
    ImGui::TextDisabled("%d physics steps per decision, %d decisions per episode", per, (int)std::lround(ep * hz));
    edSection(c, "events", [&](ejson& sec) {
        int nv = sec.contains("model_variants") ? sec["model_variants"].get<int>() : 1;
        if (ui::SliderInt("Model variants", &nv, 1, 32)) sec["model_variants"] = nv, c.changed = true;
        helpMarker("Copies of the robot model with their own random friction / mass (the startup randomization). More "
                   "covers more variety, uses more memory.");
    });
    ImGui::EndDisabled();
}

void edLearning(EdCtx& c) {
    if (!c.cat.contains("learning")) return;
    ImGui::BeginDisabled(c.locked);
    edSection(c, "learning", [&](ejson& sec) {
        for (const auto& p : c.cat["learning"]) edParam(c, p, sec);
    });
    ImGui::EndDisabled();
    ImGui::TextDisabled("Dimmed: the default. Right-click a setting to reset it.");
}

// The editor: one collapsible sub-section per part of the task. Changes go into the task document; a check runs a
// moment later; Save / Start writes the file.
void taskEditor(App& app, bool busy) {
    train::Training& tr = app.training;
    const ejson& chk = tr.checkResult();
    EdCtx c{tr, app, tr.catalog(), chk.is_object() && chk.value("ok", false) && chk.contains("names") ? chk["names"] : edNull()};
    static ejson lastNames;  // (the lists stay filled while a check of an edit with a mistake fails)
    if (c.names.is_object()) lastNames = c.names;
    EdCtx cc{tr, app, tr.catalog(), lastNames.is_object() ? lastNames : edNull()};
    cc.error = chk.is_object() && !chk.value("ok", true) ? chk.value("error", std::string()) : std::string();
    cc.locked = busy;
    // ---- status of the check
    if (!tr.catalog().is_object()) ImGui::TextDisabled("Reading the building blocks...");
    if (tr.checkRunning()) ImGui::TextDisabled("Checking the task...");
    else if (chk.is_object() && chk.value("ok", false)) {
        const ejson& sz = chk["sizes"];
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1), "%s", (icon(ic::Check) + "  Task checks out").c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("%d sensor values, %d actions, %s base", sz.value("policy_inputs", 0), sz.value("actions", 0),
                            sz.value("base", std::string("?")).c_str());
    } else if (!cc.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.55f, 0.45f, 1));
        ImGui::TextWrapped("%s", (icon(ic::Warning) + "  " + cc.error).c_str());
        ImGui::PopStyleColor();
    }
    ejson& d = tr.doc();
    // ---- about
    if (edSub("About", true)) {
        ImGui::BeginDisabled(busy);
        char desc[1024];
        snprintf(desc, sizeof(desc), "%s", d.value("description", std::string()).c_str());
        if (ui::row("Description", [&](const char* id) {
                return ImGui::InputTextMultiline(id, desc, sizeof(desc), ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 3.2f));
            }))
            d["description"] = std::string(desc), cc.changed = true;
        char robot[512];
        snprintf(robot, sizeof(robot), "%s", d.value("robot", std::string()).c_str());
        if (ui::InputText("Robot file", robot, sizeof(robot))) d["robot"] = std::string(robot), cc.changed = true;
        helpMarker("The robot (MJCF .xml or URDF), relative to the project folder. Its profile (Robot tab) says which "
                   "parts are feet, legs, wheels, hand... and its joint groups.");
        ImGui::EndDisabled();
    }
    if (edSub("Goal (commands)")) {
        helpMarker("What the robot is told to do, new each few seconds: a speed to follow, a point to reach... A task "
                   "without commands has one fixed goal (its rewards and success).");
        edSection(cc, "commands", [&](ejson& sec) { edTerms(cc, sec, "command", "+  Add command", "No commands: one fixed goal."); });
    }
    if (edSub("Rewards", true)) {
        helpMarker("What the robot learns to do: each term is scored every step and multiplied by its weight (positive: "
                   "wanted, negative: a penalty). While training, the weights stay live: drag one and watch the plots.");
        edSection(cc, "rewards", [&](ejson& sec) { edTerms(cc, sec, "reward", "+  Add reward", "No rewards yet."); });
    }
    if (edSub("End conditions (success / failure)")) {
        helpMarker("When an episode ends early: a failure (fell, touched the ground with the body...) or, with Success "
                   "on, the goal reached (held for 'Hold for' seconds).");
        edSection(cc, "terminations", [&](ejson& sec) { edTerms(cc, sec, "termination", "+  Add end condition", "None: every episode runs its full length."); });
    }
    if (edSub("Scene objects")) edObjects(cc);
    if (edSub("Control (actions)")) {
        helpMarker("How the policy drives the robot: joint position servos, speeds (wheels) or torques, for all motors or "
                   "one joint group of the robot profile.");
        edSection(cc, "actions", [&](ejson& sec) { edTerms(cc, sec, "action", "+  Add action group", "No actions: the robot cannot move."); });
    }
    if (edSub("Senses (observations)")) {
        edSection(cc, "observations", [&](ejson& obs) {
            ImGui::TextDisabled("The policy's inputs (what the real robot can sense):");
            ejson pol = obs.contains("policy") ? obs["policy"] : ejson::object();
            bool before = cc.changed;
            cc.changed = false;
            edTerms(cc, pol, "observation", "+  Add sense", "None.");
            if (cc.changed) obs["policy"] = pol;
            bool a = cc.changed;
            ImGui::Dummy(ImVec2(0, 2));
            ImGui::TextDisabled("Extra for the critic (training only, e.g. true speed, contacts):");
            ejson cr = obs.contains("critic") ? obs["critic"] : ejson::object();
            cc.changed = false;
            edTerms(cc, cr, "observation", "+  Add critic input", "None: the critic sees what the policy sees.");
            if (cc.changed) obs["critic"] = cr;
            cc.changed = cc.changed || a || before;
        });
    }
    if (edSub("Randomization")) {
        helpMarker("Variety in training so the policy copes with the real world: friction, mass, pushes, start poses, "
                   "object placement.");
        edSection(cc, "events", [&](ejson& sec) { edTerms(cc, sec, "event", "+  Add randomization", "None."); });
    }
    if (edSub("Curriculum")) edCurriculum(cc);
    if (edSub("Simulation accuracy")) edAccuracy(cc);
    if (edSub("Learning (advanced)")) edLearning(cc);
    if (cc.changed) tr.markEdited();
}

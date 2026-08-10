//
// Created by amine on 8/8/2026.
//

#ifndef ELECTRO_SOCKET_H
#define ELECTRO_SOCKET_H
#include "imgui.h"
enum class SocketType {
    input,output
};
class Socket {
public:
    std::string name;
    std::string socket_text;
    SocketType type;
    ImVec2 pos = {10,50};
    float radius = 6.f;
    ImU32 color = IM_COL32(255,255,255,255);
    Socket(
    const std::string& name,
    const SocketType& type,const std::string &socket_text,
    ImU32 color
    ) : name(name),type(type),color(color),socket_text(socket_text){}
    void draw(ImDrawList *drawlist, const ImVec2& screenPos) {
        drawlist->AddCircle(screenPos, radius, color, 12, 2.f);
        type == SocketType::input?drawlist->AddText(ImVec2(screenPos.x+10,screenPos.y-13),IM_COL32(255,255,255,255),socket_text.c_str())
            :
        drawlist->AddText(ImVec2(screenPos.x-ImGui::CalcTextSize(socket_text.c_str()).x-10,screenPos.y-13),IM_COL32(255,255,255,255),socket_text.c_str());
    }
};


#endif //ELECTRO_SOCKET_H

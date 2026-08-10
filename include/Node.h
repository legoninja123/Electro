//
// Created by amine on 8/4/2026.
//


#ifndef UNTITLED_NODE_H
#define UNTITLED_NODE_H

#include "imgui.h"
#include <string>
#include "Socket.h"
#include <vector>
struct Nodestyle {
    ImU32 bordercolor   =   IM_COL32(65, 65, 75, 255);
    ImU32 headercolor   =   IM_COL32(255,0,255,255);
    ImU32 bodycolor     =   IM_COL32(28, 28, 28,255);
    ImU32 selectedbordercolor =  IM_COL32(245, 158, 11, 255);
    ImU32 titletextcolor    =   IM_COL32(240, 240, 245, 255);
    float headerheight =32.f;
    float roundness =10.f;
    float borderthickness =1.f;
    ImVec2  titlepadding = ImVec2(12.f,7.f);
};
class Node {
public:

    std::vector<Socket> inputs;
    std::vector<Socket> outputs;
    int Id;
    std::string Title;
    ImVec2 Pos;
    ImVec2 Size;
    ImVec2 draggedoffset;
    bool ISselected =false;
    bool ISdragged  =false;
    Nodestyle style;
    Node(const int& id,const std::string& title, const ImVec2& pos,const ImVec2& size);
    void update(ImVec2 canvasoffset=ImVec2(0,0));
    void draw(ImDrawList* drawlist,const ImVec2& canvasoffset=ImVec2(0,0));

};

#endif //UNTITLED_NODE_H


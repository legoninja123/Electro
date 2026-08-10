#include "../include/Node.h"

Node::Node(const int& id,const std::string& title, const ImVec2& pos,const ImVec2& size)
    :Id(id),Title(title),Pos(pos),Size(size) { }

void Node::update(ImVec2 canvasoffset) {
    ImVec2 mousepos = ImGui::GetMousePos();
    /// nbadel el node pos lil screen pos
    ImVec2 Minpos =ImVec2(canvasoffset.x+Pos.x,canvasoffset.y+Pos.y);
    ImVec2 Maxpos =ImVec2(Minpos.x+Size.x,Minpos.y+Size.y);

    bool Ishover =
        mousepos.x>=Minpos.x &&
            mousepos.x<=Maxpos.x &&
                mousepos.y>=Minpos.y &&
                    mousepos.y<=Maxpos.y;
    if (Ishover && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        ISdragged=true;
        ISselected=true;
        draggedoffset = {
            mousepos.x-Minpos.x,mousepos.y-Minpos.y
        };
    }
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !Ishover) {
        ISselected=false;
    }
    if (ISdragged) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            Pos = {
                mousepos.x-draggedoffset.x-canvasoffset.x,mousepos.y-draggedoffset.y-canvasoffset.y
            };
        }
        else
            ISdragged = false;
    }
}

void Node::draw(ImDrawList *drawlist, const ImVec2 &canvasoffset) {
    ImVec2 Minpos = { Pos.x+canvasoffset.x,Pos.y+canvasoffset.y};
    ImVec2 Maxpos = {Minpos.x+Size.x,Minpos.y+Size.y};
    drawlist->AddRectFilled(Minpos,Maxpos,style.bodycolor,style.roundness);
    ImVec2 header_height = ImVec2(Maxpos.x,Minpos.y+style.headerheight);
    drawlist->AddRectFilled(Minpos,header_height,style.headercolor,style.roundness);
    ImVec2 textPos = ImVec2(Minpos.x + style.titlepadding.x, Minpos.y + style.titlepadding.y);
    drawlist->AddText(ImGui::GetFont(),20.f, textPos,style.titletextcolor,Title.c_str());
    ImU32 currentbordercolor = ISselected?style.selectedbordercolor : style.bordercolor;
    float currentborderthickness = ISselected?style.borderthickness:1.0f+style.borderthickness;
    drawlist->AddRect(Minpos,Maxpos,currentbordercolor,style.roundness,currentborderthickness);
    ////// el part mta el input sockets
    float startingpos = style.headerheight + 20.f;
    float spacing = 25.f;
    for (size_t i =0;i<inputs.size();i++) {
        ImVec2 socketpos= {
            Minpos.x+inputs[i].pos.x,Minpos.y+startingpos+i*spacing
        };
        inputs[i].draw(drawlist,socketpos);
    }
    for (size_t i=0 ;i<outputs.size();i++) {
        ImVec2 socketpos ={
            Maxpos.x+outputs[i].pos.x-20,
            Minpos.y+startingpos+i*spacing
        };
        outputs[i].draw(drawlist,socketpos);
    }

}

#include<iostream>
#define GLFW_INCLUDE_NONE
#include"GLFW/glfw3.h"
#include<glad/gl.h>
#include"imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "../include/Node.h"
int main() {
    // Create demo nodes
    Node node1(1, "Oscillator", ImVec2(100.0f, 150.0f), ImVec2(220.0f, 140.0f));
    Node node2(2, "Amplifier",  ImVec2(400.0f, 200.0f), ImVec2(200.0f, 120.0f));
    node1.inputs.emplace_back(
        "Frequency",
        SocketType::input,"test",IM_COL32(255,255,255, 100)
    );
    node1.inputs.emplace_back(
        "Frequency",
        SocketType::input,"tefsdfsdfst",IM_COL32(255,255,255, 100)
    );

    node2.outputs.emplace_back(
        "Frequency",
        SocketType::output,"tefsdfsdfd",IM_COL32(255,255,255, 100)
    );

    node2.inputs.emplace_back(
        "Frequency",
        SocketType::input,"tefsdfs",IM_COL32(255,255,255, 100)
    );
    // Custom header color example for node2
    node2.style.headercolor = IM_COL32(40, 140, 80, 255);

    if (!glfwInit()) {
        std::cerr << "failed to initialize glfw" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1080, 720, "Node Editor Canvas", NULL, NULL);
    if (window == nullptr) {
        std::cerr << "failed to create a window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
   // Enable VSync (caps framerate to monitor refresh rate)  glfwSwapInterval(1);

    // Load GLAD
    if (!gladLoadGL((GLADloadfunc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD" << std::endl;
        return -1;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.Fonts->AddFontFromFileTTF( "C:/Windows/Fonts/segoeui.ttf",
    20.0f);
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    while (!glfwWindowShouldClose(window)) {
        // Wait for OS events or timeout after ~16ms (60 FPS cap), sleeping the CPU thread when idle
        glfwWaitEventsTimeout(0.016);

        // Start new ImGui frame
        ImGui_ImplGlfw_NewFrame();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Node Canvas", nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMove);

        ImDrawList* drawList = ImGui::GetWindowDrawList();

        // Canvas scrolling offset (useful when adding panning later)
        ImVec2 canvasOffset = ImGui::GetCursorScreenPos();

        // Update interaction logic
        node1.update(canvasOffset);
        node2.update(canvasOffset);

        // Render nodes
        node1.draw(drawList, canvasOffset);
        node2.draw(drawList, canvasOffset);

        ImGui::End();
        ImGui::Render();

        glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
}

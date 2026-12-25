#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
// A picture of numbers into the depth target just as large (`depths`).
layout(set = 0, binding = 0) uniform texture2D images[];
layout(push_constant) uniform Constants { uint from; };
void main() {
    gl_FragDepth = texelFetch(images[from], ivec2(gl_FragCoord.xy), 0).r;
}

#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
// A finished picture into the window, scaled and sharpened, and the port's own small pictures over it. The picture comes in the
// display's own terms (an ordinary one's, or HDR10's curve with BT.2020's colours) and stays in them; only a window that takes
// linear light has an HDR10 picture turned.
layout(set = 0, binding = 0) uniform texture2D images[];
layout(set = 0, binding = 2) uniform sampler samplers[];
layout(push_constant) uniform Constants {
    uvec2 size;       // of the picture
    ivec2 origin;     // of a small picture in the window
    uint picture;     // in the table
    uint smoothed;    // a sampler: linear, clamped
    uint flags;
    float sharpen;    // how far a point moves away from its neighbours
    float level;      // a small picture's white on an HDR display, in nits; the power a picture's colours go to the display with (the game's own; 0: as they are)
};
const uint SMALL = 1, PQ = 2, LINEAR = 4;
layout(location = 0) in vec2 at;
layout(location = 0) out vec4 color;

vec3 texel(ivec2 p) {
    return texelFetch(images[picture], clamp(p, ivec2(0), ivec2(size) - 1), 0).rgb;
}
vec3 smoothly(vec2 p) {
    return textureLod(sampler2D(images[picture], samplers[smoothed]), p / vec2(size), 0.0).rgb;
}
// Larger than the picture: a curve through the nearest sixteen, held within the nearest four.
vec3 larger(vec2 p) {
    vec2 f = fract(p - 0.5);
    ivec2 o = ivec2(floor(p - 0.5));
    vec2 w[4];
    w[0] = f * (-0.5 + f * (1.0 - 0.5 * f));
    w[1] = 1.0 + f * f * (-2.5 + 1.5 * f);
    w[2] = f * (0.5 + f * (2.0 - 1.5 * f));
    w[3] = f * f * (-0.5 + 0.5 * f);
    vec3 sum = vec3(0.0), lo = vec3(1e9), hi = vec3(-1e9);
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            vec3 c = texel(o + ivec2(x - 1, y - 1));
            sum += c * w[x].x * w[y].y;
            if (x >= 1 && x <= 2 && y >= 1 && y <= 2) {
                lo = min(lo, c);
                hi = max(hi, c);
            }
        }
    }
    return clamp(sum, lo, hi);
}
// Smaller than the picture: the mean of all the pixel covers, each of the picture's pixels as far as it lies in it.
vec3 smaller(vec2 p, vec2 covers) {
    vec2 a = max(p - 0.5 * covers, vec2(0.0)), b = min(p + 0.5 * covers, vec2(size));
    ivec2 first = ivec2(floor(a)), last = min(ivec2(ceil(b)) - 1, first + 15);
    vec3 sum = vec3(0.0);
    float all_ = 0.0;
    for (int y = first.y; y <= last.y; y++) {
        float h = min(b.y, float(y + 1)) - max(a.y, float(y));
        for (int x = first.x; x <= last.x; x++) {
            float w = h * (min(b.x, float(x + 1)) - max(a.x, float(x)));
            sum += w * texel(ivec2(x, y));
            all_ += w;
        }
    }
    return sum / max(all_, 1e-6);
}
vec3 to_pq(vec3 n) {
    const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    vec3 p = pow(clamp(n / 10000.0, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));
}
vec3 from_pq(vec3 v) {
    const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    vec3 p = pow(clamp(v, 0.0, 1.0), vec3(1.0 / m2));
    return 10000.0 * pow(max(p - c1, 0.0) / (c2 - c3 * p), vec3(1.0 / m1));
}
const mat3 WIDER = mat3(0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.0880, 0.0433, 0.0114, 0.8956);
const mat3 NARROWER = mat3(1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187);

void main() {
    if ((flags & SMALL) != 0) {
        vec4 c = texelFetch(images[picture], clamp(ivec2(gl_FragCoord.xy) - origin, ivec2(0), ivec2(size) - 1), 0);
        if ((flags & (PQ | LINEAR)) != 0) {
            vec3 n = pow(max(c.rgb, 0.0), vec3(2.2)) * level;
            c.rgb = (flags & PQ) != 0 ? to_pq(WIDER * n) : n / 80.0;
        }
        color = c;
        return;
    }
    vec2 p = at * vec2(size);
    // (How many of the picture's pixels one of the window's covers.)
    vec2 covers = abs(vec2(dFdx(p.x), dFdy(p.y)));
    float most = max(covers.x, covers.y);
    vec3 c = abs(most - 1.0) < 1e-3 ? texel(ivec2(p)) : most > 1.0 ? smaller(p, covers) : larger(p);
    if (sharpen > 0.0) {
        // Away from the mean of the eight around it in the window, within what the nine reach.
        vec3 sum = vec3(0.0), lo = c, hi = c;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                if (x == 0 && y == 0) continue;
                vec3 n = smoothly(p + vec2(x, y) * covers);
                sum += n;
                lo = min(lo, n);
                hi = max(hi, n);
            }
        }
        c = clamp(c + sharpen * (c - sum * 0.125), lo, hi);
    }
    if (level > 0.0) {
        // (Half a step of noise, the same in every picture, keeps smooth areas smooth where the window has eight bits a colour.)
        c = pow(clamp(c, 0.0, 1.0), vec3(level)) + (fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0;
        c = clamp(c, 0.0, 1.0);
    }
    color = vec4((flags & LINEAR) != 0 ? NARROWER * from_pq(c) / 80.0 : c, 1.0);
}

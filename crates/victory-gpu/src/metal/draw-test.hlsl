// Test programs for the Metal backend's render pipelines (src/metal/tests.rs):
// one triangle over the whole target, from a vertex program and from a mesh
// program, and rectangle lists from vs_rect, coloured by a pixel program
// from its user data (root constants at b0 space0). Built with no root signature: the tests give each stage
// its own, as the backend does.
cbuffer UserData : register(b0, space0) { float4 colour; };

struct V { float4 position : SV_Position; };

// The corner of a triangle that covers clip space: (-1, 1), (3, 1), (-1, -3).
float4 corner(uint id)
{
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

V vs_main(uint id : SV_VertexID)
{
    V v;
    v.position = corner(id);
    return v;
}

float4 ps_main(V v) : SV_Target0
{
    return colour;
}

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void ms_main(out vertices V verts[3], out indices uint3 tris[1])
{
    SetMeshOutputCounts(3, 1);
    for (uint id = 0; id < 3; id++)
        verts[id].position = corner(id);
    tris[0] = uint3(0, 1, 2);
}

// Rectangle lists: rectangle r = vertex / 3 + instance * 8 in cell (r % 4,
// r / 4) of a 64x64 target, the 8x8 pixels at the cell's centre, three
// corners each with the right angle at corner r % 3 (the console's come in
// any order); the geometry program adds the fourth.
V vs_rect(uint id : SV_VertexID, uint instance : SV_InstanceID)
{
    uint r = id / 3 + instance * 8;
    // 0 the right angle, 1 and 2 the corners along x and y.
    uint c = (id % 3 + 3 - r % 3) % 3;
    float2 px = float2(r % 4, r / 4) * 16 + 4 + float2(c == 1 ? 8 : 0, c == 2 ? 8 : 0);
    V v;
    v.position = float4(px / 32 - 1, 0, 1);
    return v;
}

// Dual-source blending: the user data colour and a second source of halves.
struct Dual { float4 first : SV_Target0; float4 second : SV_Target1; };

Dual ps_dual(V v)
{
    Dual d;
    d.first = colour;
    d.second = float4(0.5, 0.5, 0.5, 0.5);
    return d;
}

// An input layout: positions from vertex buffer slot 0 (Metal's vertex fetch).
V vs_input(float2 position : POSITION)
{
    V v;
    v.position = float4(position, 0, 1);
    return v;
}

// Four targets, for the render target usage probe (render_target_usage_costs):
// the user data colour where its w is under a half, else per-pixel noise
// seeded by its x; each target gets the four channels in another order.
struct Four { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; };

Four ps_four(V v)
{
    uint2 p = uint2(v.position.xy);
    uint h = p.x * 1973u + p.y * 9277u + asuint(colour.x) * 26699u;
    h = (h ^ (h >> 13)) * 0x5bd1e995u;
    h ^= h >> 15;
    float4 n = float4(h & 255, (h >> 8) & 255, (h >> 16) & 255, h >> 24) / 255.0;
    float4 c = colour.w < 0.5 ? colour : n;
    Four f;
    f.a = c;
    f.b = c.yzwx;
    f.c = c.zwxy;
    f.d = c.wxyz;
    return f;
}

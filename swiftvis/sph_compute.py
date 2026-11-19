"""Experimental compute deposition for narrow SPH kernels."""

SPH_COMPUTE_WGSL = """
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<f32>>;

fn add_sums(pixel: vec2<u32>, width: u32, value: vec2<f32>) {
    let index = pixel.y * width + pixel.x;
    if (index >= arrayLength(&sums) / 2u) { return; }
    let offset = 2u * index;
    atomicAdd(&sums[offset], value.x);
    atomicAdd(&sums[offset + 1u], value.y);
}

fn deposit_floor(centre: vec2<f32>, size: vec2<u32>, integrated: vec2<f32>) {
    // At most four pixel centres on each axis can lie strictly within the
    // two-pixel support radius. Clip the square before the circular test.
    let first = max(vec2<i32>(floor(centre - 1.5)), vec2<i32>(0));
    let end = min(vec2<i32>(ceil(centre + 1.5)), vec2<i32>(size));
    let amplitude = integrated * 0.25;
    for (var y = first.y; y < end.y; y++) {
        for (var x = first.x; x < end.x; x++) {
            let coord = (vec2<f32>(f32(x), f32(y)) + 0.5 - centre) * 0.5;
            let radius_squared = dot(coord, coord);
            if (radius_squared < 1.0) {
                add_sums(vec2<u32>(u32(x), u32(y)), size.x,
                         amplitude * wendland(sqrt(radius_squared)));
            }
        }
    }
}

@compute @workgroup_size(64)
fn project_particles(@builtin(global_invocation_id) id: vec3<u32>,
                     @builtin(num_workgroups) groups: vec3<u32>) {
    let index = particle_index(id.x + id.y * groups.x * 64u);
    if (index >= arrayLength(&positions) || index >= arrayLength(&coefficients)) {
        return;
    }
    let position_h = positions[index];
    let clip = p.camera * vec4<f32>(position_h.xyz, 1.0);
    if (outside_depth(clip)) { return; }

    let radius_scale = position_h.w * abs(p.projection.xy);
    let point = beyond_sph_cutoff(position_h.xyz) ||
                below_pixel_diameter(radius_scale, clip.w, 1.0);
    if (!point && !below_pixel_diameter(radius_scale, clip.w, 4.0)) { return; }
    let size = p.projection.zw;
    let floor_scale = (4.0 / size) * clip.w;
    // Allow kernels whose centres lie outside the screen to overlap its edge.
    if (!all(abs(clip.xy) <= clip.w + floor_scale)) { return; }

    let centre = (clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5) * size;
    let pixel_radius = radius_scale * size * (0.5 / clip.w);
    let integrated = coefficients[index] * (pixel_radius.x * pixel_radius.y);
    let pixels = vec2<u32>(size);
    if (point) {
        if (all(centre >= vec2<f32>(0.0)) && all(centre < size)) {
            add_sums(vec2<u32>(centre), pixels.x, integrated);
        }
    } else {
        deposit_floor(centre, pixels, integrated);
    }
}
"""

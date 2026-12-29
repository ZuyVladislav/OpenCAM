import * as THREE from "three";
import { toolAssembly } from "./tool_assembly.js";

// Профиль зуба задан долей шага и радиусом. На передней грани нормали
// разорваны, в канавке плавно переходят от спинки к сердцевине.
function helicalCutter(tool, radius, length) {
  const count = Math.min(24, Math.max(1, Math.round(tool.flutes || 2)));
  const drill = ["drill", "engraver"].includes(tool.category);
  const ball = tool.category === "ballmill";
  const lead = drill ? radius / Math.tan((tool.tip_angle_deg || 118) * Math.PI / 360) : 0;
  const twist = Math.tan(Math.PI / 6) / radius;
  const steps = Math.min(160, Math.max(36, Math.ceil(length * twist * 10)));
  const profile = [[0,1], [.08,1], [.21,.96], [.43,.8], [.62,.63], [.78,.59], [.91,.7], [1,1]];
  const vertices = [], indices = [], colors = [];
  const tint = [0xffdf86, 0xffc554, 0xd09336, 0x926023, 0x62401c, 0x744318, 0xdc9a32, 0xffdc82]
    .map(hex => new THREE.Color(hex));
  for (let tooth = 0; tooth < count; tooth++) {
    const start = vertices.length / 3;
    for (let j = 0; j <= steps; j++) {
      const z = length * (j / steps) ** 1.35;
      const r = ball && z < radius ? Math.sqrt(z * (2 * radius - z))
        : drill && z < lead ? radius * z / lead : radius;
      const fade = THREE.MathUtils.smoothstep(z, length * .88, length);
      profile.forEach(([pitch, depth], k) => {
        const angle = (tooth + pitch) * Math.PI * 2 / count + z * twist;
        const rho = r * (depth + (1 - depth) * fade);
        const i = vertices.length / 3;
        vertices.push(rho * Math.cos(angle), rho * Math.sin(angle), z);
        colors.push(...tint[k].toArray());
        if (j && k) {
          const a = i - profile.length;
          indices.push(a - 1, a, i, a - 1, i, i - 1);
        }
      });
    }
    if (!drill && !ball) {
      const center = vertices.length / 3;
      vertices.push(0, 0, 0);
      colors.push(...tint[2].toArray());
      for (let k = 1; k < profile.length; k++) indices.push(center, start + k, start + k - 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, metalness: .78, roughness: .26, envMapIntensity: 1.38,
  }));
}

export function addRotaryTool(group, tool, steel, dark) {
  const { d, fluteL, stickout, gaugeL, bodyD, colletD, holder } = toolAssembly(tool);
  const r = d / 2, nut = colletD / 2, body = bodyD / 2;
  const bright = new THREE.MeshStandardMaterial({ color: 0xbac5ce, metalness: .92, roughness: .24 });
  const recess = new THREE.MeshStandardMaterial({ color: 0x161c23, metalness: .54, roughness: .47 });
  const turn = (z, material, points) => {
    const mesh = new THREE.Mesh(new THREE.LatheGeometry(points.map(([x,y]) => new THREE.Vector2(x,y)), 96), material);
    mesh.rotation.x = Math.PI / 2;
    mesh.position.z = z;
    group.add(mesh);
  };
  group.add(helicalCutter(tool, r, fluteL));
  turn(fluteL, bright, [[0,0],[r,0],[r,stickout-fluteL],[0,stickout-fluteL]]);
  const h = Math.min(18, gaugeL * .32);
  turn(stickout, dark, [[0,0],[nut*.79,0],[nut,2],[nut,h-1.5],[nut-.9,h],[0,h]]);
  turn(stickout, bright, [[nut-.1,1.9],[nut+.06,2.1],[nut+.06,2.9],[nut,3]]);
  turn(stickout, recess, [[nut,4],[nut+.04,4.1],[nut+.04,4.9],[nut,5]]);
  // Пазы под ключ на гранях цанги.
  for (let i = 0; i < 8; i++) {
    const a = i * Math.PI / 4;
    const slot = new THREE.Mesh(new THREE.BoxGeometry(.38, 2.4, h * .44), recess);
    slot.position.set(nut * Math.cos(a), nut * Math.sin(a), stickout + h * .61);
    slot.rotation.z = a;
    group.add(slot);
  }
  const shoulder = gaugeL * .69;
  turn(stickout, steel, [[0,h],[nut*.81,h],[nut*.81,h+1],[body*.73,shoulder-1],[body*.76,shoulder],[0,shoulder]]);
  turn(stickout, dark, [[0,shoulder],[body-.9,shoulder],[body,shoulder+1],[body,gaugeL-1],[body-1,gaugeL],[0,gaugeL]]);
  turn(stickout, bright, [[body,shoulder+1],[body+.07,shoulder+1.2],[body+.07,shoulder+2],[body,shoulder+2.2]]);
  turn(stickout, recess, [[body,gaugeL-6],[body+.05,gaugeL-5.8],[body+.05,gaugeL-4],[body,gaugeL-3.8]]);
  const top = stickout + gaugeL;
  const lip = body * (/^HSK/i.test(holder.taper) ? 1.16 : 1.27);
  turn(top, bright, [[0,0],[lip-.8,0],[lip,.8],[lip,3],[lip-2,4.6],[lip-2,6.4],[lip,8],[lip,9],[0,9]]);
  turn(top, dark, [[0,9],[lip,9],[lip,22],[lip-1,23],[0,23]]);
}

// Вершина пластины остается в начале координат кадра. Державка уходит вдоль +X.
export function addInsert(group, tool, dark, steel) {
  const narrow = ["grooving", "parting"].includes(tool.category);
  const half = narrow ? (tool.width || 3.2) / 2 : tool.category === "turning_finish" ? 2.45 : 4.35;
  const points = narrow
    ? [[.12,-half],[2,-half],[3,-half*.74],[11,-half*.74],[11,half*.74],[3,half*.74],[2,half],[.12,half]]
    : [[.12,0],[5.7,-half],[11.3,0],[5.7,half]];
  const gold = new THREE.MeshStandardMaterial({ color: 0xf2b345, metalness: .73, roughness: .26, envMapIntensity: 1.3 });
  const shape = new THREE.Shape(points.map(([x,y]) => new THREE.Vector2(x,y)));
  const insert = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, {
    depth: 2.45, bevelSegments: 2, bevelSize: .11, bevelThickness: .15, steps: 1,
  }), gold);
  insert.rotation.x = -Math.PI / 2;
  insert.position.y = -2.55;
  group.add(insert);
  const seat = new THREE.Mesh(new THREE.BoxGeometry(10, 3.6, narrow ? half*1.5 : 7.6), steel);
  seat.position.set(7.1, -4.51, 0);
  group.add(seat);
  const screwR = Math.min(1.48, half*.59);
  const screw = new THREE.Mesh(new THREE.CylinderGeometry(screwR, screwR*.82, .45, 32), dark);
  screw.position.set(5.7,.17,0);
  const hex = new THREE.Mesh(new THREE.CylinderGeometry(screwR*.54, screwR*.54, .08, 6), steel);
  hex.position.set(5.7,.41,0);
  group.add(screw, hex);
}

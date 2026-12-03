// An isometric projection of a convex loss, with the actual gradient-descent path.
function drawLossSurface(svg) {
  const project = (u, v) => {
    const loss = 0.70*u*u + 0.28*u*v + 0.38*v*v;
    return [255 + 65*u + 39*v, 159 - 6*u + 20*v - 21*loss];
  };
  const xy = (point) => point.map(x => x.toFixed(2)).join(',');
  const surface = [];
  const size = 23;
  // A larger v and a smaller u face the viewer. Draw back to front.
  for (let j = 0; j < size; j++) {
    for (let i = size - 1; i >= 0; i--) {
      const u = -2 + 4*i/size, v = -2 + 4*j/size, d = 4/size;
      const vertices = [[u,v],[u+d,v],[u+d,v+d],[u,v+d]].map(([a,b]) => xy(project(a,b)));
      const light = Math.round(23 + 8*(1-u/2) + 2*(1+v/2));
      surface.push('<polygon points="' + vertices.join(' ') + '" fill="hsl(151 31% ' + light + '%)" stroke="#a9eab5" stroke-opacity=".73" stroke-width=".62" stroke-linejoin="round"/>');
    }
  }
  let u = -1.9, v = -1.67;
  const steps = [];
  for (let i = 0; i < 12; i++) {
    steps.push(project(u,v));
    const du = 1.4*u + .28*v, dv = .28*u + .76*v;
    u -= .20*du;
    v -= .20*dv;
  }
  svg.innerHTML = '<g>' + surface.join('') + '</g>' +
    '<polyline points="' + steps.map(xy).join(' ') + '" fill="none" stroke="#ffcf86" stroke-width="2.4"/>' +
    steps.filter((_,i) => [0,1,2,4,8].includes(i)).map(([x,y],i) =>
      '<circle cx="' + x + '" cy="' + y + '" r="' + (i ? 2.4 : 4.3) + '" fill="#ffcd87" stroke="#553e24" stroke-width="1.1"/>'
    ).join('') +
    '<g fill="#d0e5d3" font-family="ui-monospace,monospace" font-size="12"><text x="360" y="202">L(w₁, w₂)</text></g>';
}

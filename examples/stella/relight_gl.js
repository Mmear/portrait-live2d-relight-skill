/**
 * WebGL 2D Relighting Engine for Kasumi Live2D Studio (v2: Contact AO + 16-step 3D Depth Raymarch Shadows).
 *
 * Takes 3 synchronized animated offscreen canvases (832x1248):
 *   - colorBuf : RGBA animated Live2D character color
 *   - normalBuf: RGBA encoded smooth stylized normals (128 + 127*N)
 *   - dmBuf    : RGBA where R = layered Z-depth, G = metallic/specular mask, B = rim weight
 */
window.KasumiRelightGL = (function () {
  const VERT_SRC = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  const FRAG_SRC = `
    precision mediump float;
    varying vec2 vUv;

    uniform sampler2D uColor;
    uniform sampler2D uNormal;
    uniform sampler2D uDM;

    uniform vec3 uLightPos;     // xy in 0..1 canvas UV, z = height (0.12..1.2)
    uniform vec3 uKeyColor;     // warm/cool main light tint
    uniform vec3 uShadowColor;  // hue-shifted shadow ambient tint (never muddy black)
    uniform vec3 uRimColor;     // silhouette rim light color
    uniform float uIntensity;
    uniform float uCelHard;     // 0 = smooth, 1 = crisp gouache cel split
    uniform float uShadowStr;   // layered depth raymarch shadow strength
    uniform float uAoStr;       // inter-layer contact ambient occlusion strength
    uniform float uRimStr;
    uniform float uSpecStr;
    uniform int uViewMode;      // 0=Lit, 1=Clay, 2=Normal, 3=Depth

    void main() {
      vec4 col = texture2D(uColor, vUv);
      if (col.a < 0.01) {
        gl_FragColor = vec4(0.0);
        return;
      }

      vec4 nTex = texture2D(uNormal, vUv);
      vec4 dm = texture2D(uDM, vUv);

      // Decode tangent normal (screen Y points down, tangent +Y points up)
      vec3 N = normalize(nTex.rgb * 2.0 - 1.0);
      float depth = dm.r;
      float metal = dm.g;
      float rimW  = dm.b;

      if (uViewMode == 2) {
        gl_FragColor = vec4(nTex.rgb, col.a);
        return;
      }
      if (uViewMode == 3) {
        gl_FragColor = vec4(vec3(depth), col.a);
        return;
      }

      // 1. Inter-Layer Contact Ambient Occlusion (8 radial dirs x 2 rings)
      //    Darkens crevices where a closer layer overhangs a deeper layer
      //    (chin over neck, front bangs over forehead, front skirt over legs, body over back hair!)
      float ao = 0.0;
      if (uAoStr > 0.01) {
        vec2 aspect = vec2(1.0, 1.0);
        for (int i = 0; i < 8; i++) {
          float ang = float(i) * 0.785398;
          vec2 dir = vec2(cos(ang), sin(ang)) * aspect;
          // Near ring (~10px) and mid ring (~24px)
          vec4 s1 = texture2D(uDM, vUv + dir * 0.012);
          vec4 s2 = texture2D(uDM, vUv + dir * 0.028);
          float d1 = (s1.a > 0.85) ? clamp((s1.r - depth - 0.055) * 4.0, 0.0, 1.0) : 0.0;
          float d2 = (s2.a > 0.85) ? clamp((s2.r - depth - 0.075) * 2.8, 0.0, 1.0) : 0.0;
          ao += d1 * 0.14 + d2 * 0.07;
        }
        ao = clamp(ao, 0.0, 0.92) * uAoStr;
      }

      // 2. 3D Light Vector from pixel to draggable Light Orb
      vec2 delta = uLightPos.xy - vUv;
      vec3 L3 = vec3(delta.x * 1.0, -delta.y, uLightPos.z);
      float dist = length(L3);
      vec3 L = L3 / max(dist, 0.0001);
      float atten = clamp(1.24 / (0.58 + dist * 0.72), 0.50, 1.38);

      float ndotl = dot(N, L);

      // 3. True 16-Step 3D Depth-Raymarching Cast Shadow toward the light orb
      //    Front hair casts onto forehead, head casts onto neck/torso, naginata casts onto kimono, body casts onto back hair!
      float castShadow = 0.0;
      if (uShadowStr > 0.01) {
        vec2 rayDir = normalize(delta + vec2(1e-5));
        // Step up to ~95px toward light in UV space
        vec2 stepUv = rayDir * vec2(0.0072, 0.0048);
        float zSlope = clamp(uLightPos.z / max(length(delta), 0.18), 0.18, 2.2) * 0.018;
        for (int i = 1; i <= 16; i++) {
          float fi = float(i);
          vec2 sUv = vUv + stepUv * fi;
          vec4 sDm = texture2D(uDM, sUv);
          float rayZ = depth + 0.065 + zSlope * fi;
          if (sDm.a > 0.85 && sDm.r > rayZ) {
            // Closer occluders cast crisper, stronger shadows; distant ones soften
            float w = smoothstep(17.0, 1.0, fi);
            castShadow = max(castShadow, w * 0.95);
          }
        }
        castShadow *= uShadowStr;
      }

      // 4. Smooth Studio Matte Clay Diagnostic Render (mid-grey exposure like ZBrush/MoGe, never blown out!)
      if (uViewMode == 1) {
        float wrapDiff = clamp((ndotl + 0.12) / 1.12, 0.0, 1.0);
        float keyClay = pow(wrapDiff, 1.15) * (1.0 - castShadow * 0.78);
        float rimClay = pow(clamp(1.0 - max(N.z, 0.0), 0.0, 1.0), 2.5) * 0.14 * (1.0 - ao * 0.6);
        float clayVal = (0.14 + 0.68 * keyClay * clamp(atten, 0.65, 1.05) + rimClay) * (1.0 - ao * 0.65);
        vec3 clayCol = vec3(clayVal * 0.97, clayVal * 0.98, clayVal * 1.00);
        gl_FragColor = vec4(clamp(clayCol, 0.0, 1.0), col.a);
        return;
      }

      // 5. 3D Sculpted Gouache Relighting (preserves full NB3 sculpted form + crisp terminator + zero white blowout!)
      // Continuous 3D form shading across braids, hair waves, kimono folds & pleats
      float formShade = pow(clamp((ndotl + 0.16) / 1.16, 0.0, 1.0), 1.15);
      // Optional stylized cel terminator that STILL keeps 45% continuous 3D sculpting inside the lit area
      float bandWidth = mix(0.45, 0.12, uCelHard);
      float celStep = smoothstep(-0.04 - bandWidth * 0.5, -0.04 + bandWidth * 0.5, ndotl);
      float sculptedLit = mix(formShade, celStep * (0.50 + 0.50 * formShade), uCelHard * 0.65);

      // Apply directional 16-step cast shadow cleanly
      float litFactor = sculptedLit * (1.0 - castShadow * 0.80);

      // Subtle warm/rich saturation boost right along the shadow terminator (classic gouache/anime depth)
      float terminator = exp(-pow((ndotl + 0.02) / 0.18, 2.0)) * (1.0 - castShadow * 0.5);

      // Detect pale peach skin for Subsurface Scattering (SSS) warm shadow protection
      // Prevents cool blue-slate shadows from turning porcelain anime skin into grey/blue "gloves & mask"!
      float skinMask = smoothstep(0.72, 0.88, col.r)
                     * smoothstep(0.03, 0.09, col.r - col.g)
                     * smoothstep(0.06, 0.14, col.r - col.b)
                     * (1.0 - metal);

      // Keep attenuation well-behaved so light kimono fabrics never blow out to clipped white
      float litAtten = clamp(atten, 0.65, 1.06);
      vec3 skinShadow = vec3(0.84, 0.68, 0.66); // warm rosy-peach SSS shadow for skin
      vec3 effShadowColor = mix(uShadowColor, skinShadow, skinMask * 0.85);
      vec3 shadowTint = effShadowColor * (0.78 + 0.22 * formShade) * (1.0 - ao * mix(0.58, 0.28, skinMask));
      vec3 effKeyColor = mix(uKeyColor, max(uKeyColor, vec3(1.04, 0.99, 0.96)), skinMask * 0.75);
      vec3 litTint = effKeyColor * (0.84 + 0.28 * uIntensity) * litAtten * (1.0 - ao * mix(0.34, 0.14, skinMask));
      vec3 lightCol = mix(shadowTint, litTint, litFactor);
      // Subtle warm SSS terminator glow (stronger on skin, gentle on cloth)
      lightCol *= mix(vec3(1.0), mix(vec3(1.06, 0.98, 0.94), vec3(1.12, 0.97, 0.92), skinMask), terminator * 0.42);

      // 6. Metallic Specular (blade & gold obi/ornaments ONLY — never skin!)
      vec3 V = vec3(0.0, 0.0, 1.0);
      vec3 H = normalize(L + V);
      float ndoth = max(dot(N, H), 0.0);
      float specPow = mix(20.0, 42.0, metal);
      float specAmt = pow(ndoth, specPow) * metal * uSpecStr * (1.0 - castShadow * 0.85) * (1.0 - ao * 0.5);
      vec3 specCol = mix(vec3(1.0), uKeyColor, 0.35) * specAmt * 1.1;

      // 7. Silhouette Rim Light (attenuated inside occluded crevices)
      float fresnel = pow(clamp(1.0 - max(N.z, 0.0), 0.0, 1.0), 2.1);
      float lightEdge = clamp(ndotl * 0.55 + 0.55, 0.0, 1.0);
      vec3 rimCol = uRimColor * fresnel * lightEdge * rimW * uRimStr * (1.0 - castShadow * 0.65) * (1.0 - ao * 0.72) * 0.78;

      vec3 rawRgb = col.rgb * lightCol + specCol + rimCol;
      // Soft filmic highlight rolloff so bright kimono/face areas stay textured instead of clipping to flat white
      vec3 finalRgb = rawRgb / (1.0 + max(rawRgb - 0.82, vec3(0.0)) * 0.85);
      gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), col.a);
    }
  `;

  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error("RelightGL shader error:", gl.getShaderInfoLog(s));
    }
    return s;
  }

  function createTex(gl) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return t;
  }

  function create(width, height) {
    const glCanvas = document.createElement("canvas");
    glCanvas.width = width;
    glCanvas.height = height;
    const gl = glCanvas.getContext("webgl", { alpha: true, premultipliedAlpha: false, antialias: true });
    if (!gl) return null;

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT_SRC));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const texColor = createTex(gl);
    const texNormal = createTex(gl);
    const texDM = createTex(gl);

    const loc = {
      uColor: gl.getUniformLocation(prog, "uColor"),
      uNormal: gl.getUniformLocation(prog, "uNormal"),
      uDM: gl.getUniformLocation(prog, "uDM"),
      uLightPos: gl.getUniformLocation(prog, "uLightPos"),
      uKeyColor: gl.getUniformLocation(prog, "uKeyColor"),
      uShadowColor: gl.getUniformLocation(prog, "uShadowColor"),
      uRimColor: gl.getUniformLocation(prog, "uRimColor"),
      uIntensity: gl.getUniformLocation(prog, "uIntensity"),
      uCelHard: gl.getUniformLocation(prog, "uCelHard"),
      uShadowStr: gl.getUniformLocation(prog, "uShadowStr"),
      uAoStr: gl.getUniformLocation(prog, "uAoStr"),
      uRimStr: gl.getUniformLocation(prog, "uRimStr"),
      uSpecStr: gl.getUniformLocation(prog, "uSpecStr"),
      uViewMode: gl.getUniformLocation(prog, "uViewMode"),
    };

    gl.uniform1i(loc.uColor, 0);
    gl.uniform1i(loc.uNormal, 1);
    gl.uniform1i(loc.uDM, 2);

    function upload(unit, tex, sourceCanvas) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);
    }

    return {
      canvas: glCanvas,
      render(colorCanvas, normalCanvas, dmCanvas, cfg) {
        gl.viewport(0, 0, width, height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);

        upload(0, texColor, colorCanvas);
        upload(1, texNormal, normalCanvas);
        upload(2, texDM, dmCanvas);

        gl.uniform3f(loc.uLightPos, cfg.lx, cfg.ly, cfg.lz);
        gl.uniform3f(loc.uKeyColor, cfg.keyColor[0], cfg.keyColor[1], cfg.keyColor[2]);
        gl.uniform3f(loc.uShadowColor, cfg.shadowColor[0], cfg.shadowColor[1], cfg.shadowColor[2]);
        gl.uniform3f(loc.uRimColor, cfg.rimColor[0], cfg.rimColor[1], cfg.rimColor[2]);
        gl.uniform1f(loc.uIntensity, cfg.intensity);
        gl.uniform1f(loc.uCelHard, cfg.celHard);
        gl.uniform1f(loc.uShadowStr, cfg.shadowStr);
        gl.uniform1f(loc.uAoStr, cfg.aoStr !== undefined ? cfg.aoStr : 0.78);
        gl.uniform1f(loc.uRimStr, cfg.rimStr);
        gl.uniform1f(loc.uSpecStr, cfg.specStr);
        gl.uniform1i(loc.uViewMode, cfg.viewMode);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      },
    };
  }

  return { create };
})();

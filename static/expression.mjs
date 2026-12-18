const clamp01 = (value) => Math.max(0, Math.min(1, value));

export function extractExpressionFeatures(landmarks, categories) {
  const blendshapes = new Map(categories.map(({ categoryName, score }) => [categoryName, score]));
  const value = (name) => blendshapes.get(name) ?? 0;
  const faceHeight = Math.max(0.001, Math.abs(landmarks[10].y - landmarks[152].y));
  const mouthCenterY = (landmarks[13].y + landmarks[14].y) / 2;
  const leftCornerDown = (landmarks[61].y - mouthCenterY) / faceHeight;
  const rightCornerDown = (landmarks[291].y - mouthCenterY) / faceHeight;
  const leftEyeCenter = { x: (landmarks[33].x + landmarks[133].x) / 2, y: (landmarks[33].y + landmarks[133].y) / 2 };
  const rightEyeCenter = { x: (landmarks[263].x + landmarks[362].x) / 2, y: (landmarks[263].y + landmarks[362].y) / 2 };
  const eyeDistance = Math.max(0.001, Math.abs(rightEyeCenter.x - leftEyeCenter.x));
  const eyeMidpointX = (leftEyeCenter.x + rightEyeCenter.x) / 2;

  return {
    smile: (value("mouthSmileLeft") + value("mouthSmileRight")) / 2,
    cheekSquint: (value("cheekSquintLeft") + value("cheekSquintRight")) / 2,
    frownLeft: value("mouthFrownLeft"),
    frownRight: value("mouthFrownRight"),
    browInnerUp: value("browInnerUp"),
    browDown: (value("browDownLeft") + value("browDownRight")) / 2,
    eyeSquint: (value("eyeSquintLeft") + value("eyeSquintRight")) / 2,
    eyeBlink: (value("eyeBlinkLeft") + value("eyeBlinkRight")) / 2,
    mouthPress: (value("mouthPressLeft") + value("mouthPressRight")) / 2,
    mouthShrugLower: value("mouthShrugLower"),
    leftCornerDown,
    rightCornerDown,
    cornerDrop: Math.min(leftCornerDown, rightCornerDown),
    faceWidth: Math.abs(landmarks[234].x - landmarks[454].x),
    yaw: Math.abs(landmarks[1].x - eyeMidpointX) / (eyeDistance / 2),
    roll: Math.abs(rightEyeCenter.y - leftEyeCenter.y) / eyeDistance,
  };
}

function activation(value, baseline, deadZone, range) {
  return clamp01((value - (baseline ?? 0) - deadZone) / range);
}

export function classifyExpressionFeatures(features, baseline = {}, qualityScale = 1) {
  const smile = activation(features.smile, baseline.smile, 0.12, 0.42);
  const cheekSmile = activation(features.cheekSquint, baseline.cheekSquint, 0.08, 0.4);
  const mouthCorner = activation(features.cornerDrop, baseline.cornerDrop, 0.008, 0.05);
  const mouthFrown = activation(Math.min(features.frownLeft, features.frownRight), Math.min(baseline.frownLeft ?? 0, baseline.frownRight ?? 0), 0.06, 0.34);
  const browLift = activation(features.browInnerUp, baseline.browInnerUp, 0.08, 0.38);
  const browFurrow = activation(features.browDown, baseline.browDown, 0.08, 0.4);
  const eyeNarrow = activation(features.eyeSquint, baseline.eyeSquint, 0.08, 0.4);
  const eyelidLower = activation(features.eyeBlink, baseline.eyeBlink, 0.18, 0.48);
  const lipTension = Math.max(
    activation(features.mouthPress, baseline.mouthPress, 0.08, 0.4),
    activation(features.mouthShrugLower, baseline.mouthShrugLower, 0.08, 0.4),
  );

  const happy = (0.78 * smile + 0.22 * cheekSmile) * qualityScale;
  const sadMouth = Math.max(mouthCorner, mouthFrown);
  const sadSupport = Math.max(browLift, 0.78 * browFurrow, lipTension, 0.65 * eyelidLower);
  const sad = (0.64 * sadMouth + 0.36 * sadSupport) * qualityScale;
  const angry = Math.max(browFurrow, eyeNarrow) * qualityScale;

  const eligible = [];
  if (happy >= 0.46) eligible.push(["happy", happy]);
  if (sadMouth >= 0.28 && sadSupport >= 0.2 && sad >= 0.43 && happy < 0.6) eligible.push(["sad", sad]);
  if (angry >= 0.48 && happy < 0.68) eligible.push(["angry", angry]);
  eligible.sort((first, second) => second[1] - first[1]);

  const evidence = {
    happy: `雙側微笑 ${Math.round(smile * 100)}%；眼角微笑 ${Math.round(cheekSmile * 100)}%`,
    sad: `雙側嘴角下垂 ${Math.round(mouthCorner * 100)}%；雙側 frown ${Math.round(mouthFrown * 100)}%；眉心上提 ${Math.round(browLift * 100)}%；眉頭收攏 ${Math.round(browFurrow * 100)}%；嘴唇收緊 ${Math.round(lipTension * 100)}%；上眼皮下垂線索 ${Math.round(eyelidLower * 100)}%`,
    angry: `眉頭收攏 ${Math.round(browFurrow * 100)}%；瞇眼 ${Math.round(eyeNarrow * 100)}%`,
  };

  return {
    scores: { happy, sad, angry },
    signals: { smile, mouthCorner, mouthFrown, browLift, browFurrow, eyeNarrow, eyelidLower, lipTension, sadMouth, sadSupport },
    emotion: eligible[0]?.[0] ?? null,
    evidence,
  };
}

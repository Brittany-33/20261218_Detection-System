import test from "node:test";
import assert from "node:assert/strict";
import { classifyExpressionFeatures, extractExpressionFeatures } from "../static/expression.mjs";

function neutralFeatures(overrides = {}) {
  return {
    smile: 0,
    cheekSquint: 0,
    frownLeft: 0,
    frownRight: 0,
    browInnerUp: 0,
    browDown: 0,
    eyeSquint: 0,
    eyeBlink: 0,
    mouthPress: 0,
    mouthShrugLower: 0,
    leftCornerDown: 0,
    rightCornerDown: 0,
    cornerDrop: 0,
    faceWidth: 0.3,
    yaw: 0,
    roll: 0,
    ...overrides,
  };
}

test("自然表情不會被判定為三種目標表情", () => {
  const result = classifyExpressionFeatures(neutralFeatures());
  assert.equal(result.emotion, null);
  assert.ok(Object.values(result.scores).every((score) => score < 0.46));
});

test("開心需要明確的雙側微笑特徵", () => {
  const result = classifyExpressionFeatures(neutralFeatures({ smile: 0.82, cheekSquint: 0.34 }));
  assert.equal(result.emotion, "happy");
});

test("難過使用雙側嘴角下垂和眉眼或嘴唇的第二組線索", () => {
  const result = classifyExpressionFeatures(neutralFeatures({
    leftCornerDown: 0.055,
    rightCornerDown: 0.052,
    cornerDrop: 0.052,
    frownLeft: 0.42,
    frownRight: 0.4,
    browInnerUp: 0.4,
    browDown: 0.2,
    mouthPress: 0.3,
  }));
  assert.equal(result.emotion, "sad");
  assert.match(result.evidence.sad, /雙側嘴角下垂/);
});

test("雙側嘴角下垂加眉心上提可判難過，即使 frown blendshape 偏低", () => {
  const result = classifyExpressionFeatures(neutralFeatures({
    leftCornerDown: 0.05,
    rightCornerDown: 0.052,
    cornerDrop: 0.05,
    browInnerUp: 0.35,
  }));
  assert.equal(result.emotion, "sad");
});

test("單側嘴角下垂不會單獨觸發難過", () => {
  const result = classifyExpressionFeatures(neutralFeatures({
    leftCornerDown: 0.06,
    rightCornerDown: -0.005,
    cornerDrop: -0.005,
    frownLeft: 0.5,
    frownRight: 0,
  }));
  assert.equal(result.emotion, null);
});

test("皺眉可以單獨成為生氣線索", () => {
  const result = classifyExpressionFeatures(neutralFeatures({ browDown: 0.62 }));
  assert.equal(result.emotion, "angry");
});

test("瞇眼可以單獨成為生氣線索", () => {
  const result = classifyExpressionFeatures(neutralFeatures({ eyeSquint: 0.58 }));
  assert.equal(result.emotion, "angry");
});

test("明顯微笑與下垂嘴角同時出現時優先判為開心", () => {
  const result = classifyExpressionFeatures(neutralFeatures({
    smile: 0.9,
    cheekSquint: 0.4,
    cornerDrop: 0.055,
    frownLeft: 0.45,
    frownRight: 0.45,
    browInnerUp: 0.42,
  }));
  assert.equal(result.emotion, "happy");
});

test("個人自然表情校正值可抑制原有嘴角或眉眼差異", () => {
  const baseline = neutralFeatures({ cornerDrop: 0.025, frownLeft: 0.16, frownRight: 0.15, browInnerUp: 0.16 });
  const result = classifyExpressionFeatures(baseline, baseline);
  assert.equal(result.emotion, null);
  assert.equal(result.signals.sadMouth, 0);
});

test("從 Face Landmarker 特徵點與 blendshape 分數擷取難過線索", () => {
  const landmarks = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5 }));
  landmarks[10].y = 0.1;
  landmarks[152].y = 0.9;
  landmarks[13].y = 0.49;
  landmarks[14].y = 0.51;
  landmarks[61].y = 0.55;
  landmarks[291].y = 0.56;
  landmarks[33] = { x: 0.35, y: 0.4 };
  landmarks[133] = { x: 0.4, y: 0.4 };
  landmarks[263] = { x: 0.6, y: 0.4 };
  landmarks[362] = { x: 0.65, y: 0.4 };
  const features = extractExpressionFeatures(landmarks, [
    { categoryName: "mouthFrownLeft", score: 0.4 },
    { categoryName: "mouthFrownRight", score: 0.38 },
    { categoryName: "browInnerUp", score: 0.3 },
  ]);
  assert.ok(features.leftCornerDown > 0);
  assert.ok(features.rightCornerDown > 0);
  assert.equal(features.frownLeft, 0.4);
  assert.equal(features.browInnerUp, 0.3);
});

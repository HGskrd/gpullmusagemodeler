const { webkit } = require("playwright"),
  fs = require("fs"),
  assert = require("node:assert/strict");
(async () => {
  const browser = await webkit.launch({ headless: true });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  page.setDefaultTimeout(9000);
  const errors = [];
  page.on("pageerror", (err) => {
    errors.push(err.message);
    console.log(err.message);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push(r.status() + " " + r.url());
  });
  const loc = (s) => page.locator(s);
  const click = (s) => loc(s).first().click();
  const base = "http://127.0.0.1:" + Number(process.argv[2]);
  const chart = async () => {
    await page.waitForFunction(
      () =>
        document.querySelector("#mc svg path, #mc canvas") &&
        document.querySelector("#chartAccessibleSummary").textContent.length >
          50,
    );
    console.log(
      "chart",
      (await loc("#chartAccessibleSummary").textContent()).trim().slice(0, 145),
    );
  };
  try {
    await page.goto(base);
    await loc("#main-content:not([inert])").waitFor();
    await click('[hx-post="/session/reset"]');
    await click('[hx-post="/session/reset"]');
    await loc("[data-picker=model]:disabled").waitFor();
    await click("[data-picker=gpu]");
    await click("[data-gpu-key=H100]");
    await click("[data-picker=model]:enabled");
    await loc("[data-model-search]").fill("llama");
    await click('[data-model-row][hx-vals*=\\\"l8\\\"]');
    await loc(".mr-name b").waitFor();
    assert.equal(await loc(".mr-name b").textContent(), "Llama 3.1 8B");
    await chart();
    assert.match(
      await loc("#chartAccessibleSummary").textContent(),
      /Llama 3.1 8B.*[1-9]\d* points/,
    );
    const sel = loc("select[name=artifact_id]");
    const alt = await sel
      .locator("option:not(:checked)")
      .first()
      .getAttribute("value");
    await Promise.all([
      page.waitForResponse((r) => r.url().includes("/model/artifact")),
      sel.selectOption(alt),
    ]);
    await page.waitForFunction(
      (v) => document.querySelector("select[name=artifact_id]").value === v,
      alt,
    );
    await click("#compareBtn");
    await loc("#closeCompareBtn").waitFor();
    await click("[data-mode=decision]");
    await click("[data-mode=caching]");
    await click("[data-mode=usercapacity]");
    await loc("[data-mode=usercapacity][aria-pressed=true]").waitFor();
    await page.waitForFunction(() =>
      document
        .querySelector("#chartAccessibleSummary")
        .textContent.includes("User Capacity chart"),
    );
    await chart();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      click('[onclick="exportScenario()"]'),
    ]);
    const path = await download.path();
    const payload = JSON.parse(fs.readFileSync(path));
    assert.equal(payload.panel_b.models[0].artifact_id, alt);
    await click('[hx-post="/session/reset"]');
    await click('[hx-post="/session/reset"]');
    await loc("[data-picker=model]:disabled").waitFor();
    await loc("#scenarioImportInput").setInputFiles({
      name: "pair.json",
      mimeType: "application/json",
      buffer: fs.readFileSync(path),
    });
    await loc("#closeCompareBtn").waitFor();
    assert.equal(await loc(".mr-name b").count(), 2);
    await chart();
    await page.setViewportSize({ width: 390, height: 844 });
    await click("[data-picker=model]");
    await loc("[data-model-search]").waitFor();
    await page.waitForLoadState("networkidle");
    const rect = await loc(".picker:visible").first().boundingBox();
    console.log("mobile picker", rect);
    assert(rect.x >= -1 && rect.x + rect.width <= 391);
    await page.goto(base + "/admin");
    await loc("#password").fill(process.env.PLANNER_ADMIN_PASSWORD);
    await click("button[type=submit]");
    await page.waitForURL(/\/admin$/);
    for (const key of ["audience", "people", "demand", "snapshots"]) {
      await page.goto(base + "/admin/" + key, { waitUntil: "networkidle" });
      assert((await page.title()).includes("Admin"));
      assert.equal(new URL(page.url()).pathname, "/admin/" + key);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});

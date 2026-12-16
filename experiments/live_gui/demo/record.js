// Records one live-GUI demo scenario with Playwright (recordVideo). Usage: node record.js <scenario> [--dry]; driven by record.sh.
const { chromium } = require('playwright');
const scenario = process.argv[2], dry = process.argv.includes('--dry');
const W = 1440, H = 900;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1,
    ...(dry ? {} : { recordVideo: { dir: '/out/raw', size: { width: W, height: H } } }) });
  const page = await context.newPage(); const t0 = Date.now(); const marks = []; const mark = (k) => marks.push([k, (Date.now() - t0) / 1000]);
  page.on('pageerror', (e) => console.log('PAGEERROR', e.message));
  const step = async (title, sub) => {
    await page.evaluate(([t, s]) => {
      let b = document.getElementById('__chapter');
      if (!b) {
        b = document.createElement('div'); b.id = '__chapter';
        b.style.cssText = 'position:fixed;left:50%;top:64px;transform:translateX(-50%);z-index:99;background:rgba(15,18,23,.94);color:#fff;padding:12px 22px;border-radius:10px;font:500 16px/1.35 "Plex Sans",sans-serif;box-shadow:0 12px 30px rgba(0,0,0,.25);text-align:center;transition:opacity .4s';
        document.body.appendChild(b);
      }
      b.innerHTML = `<div>${t}</div>` + (s ? `<div style="font:400 13px 'Plex Mono',monospace;color:#9ba4b0;margin-top:3px">${s}</div>` : '');
      b.style.opacity = '1'; clearTimeout(window.__chT); window.__chT = setTimeout(() => (b.style.opacity = '0'), 3200);
    }, [title, sub || '']);
    await sleep(1200);
  };
  const ended = async (timeout = 240000) => {
    await page.waitForFunction(() => !document.querySelector('#verdict').classList.contains('show'), null, { timeout: 60000 });
    await page.waitForFunction(() => document.querySelector('#verdict').classList.contains('show'), null, { timeout }); mark('verdict');
    await sleep(3500);
    return { big: await page.textContent('#vBig'), sub: await page.textContent('#vSub'), match: await page.textContent('#vMatch') };
  };
  const loadTrial = async (n) => {
    await page.click('#srcBench');
    const row = page.locator('.trial', { has: page.locator('.n', { hasText: `#${String(n).padStart(4, '0')}` }) });
    await row.scrollIntoViewIfNeeded(); await row.click(); await sleep(500);
    await page.click('#loadG0');
    await page.waitForFunction((t) => document.querySelector('#sceneTitle').textContent.includes(t), `#${String(n).padStart(4, '0')}`, { timeout: 60000 });
    await sleep(1500);
  };
  const draw = async (seed) => {
    await page.click('#srcRandom'); await sleep(400);
    await page.fill('#seed', String(seed)); await sleep(300); await page.click('#draw');
    await page.waitForFunction((t) => document.querySelector('#sceneTitle').textContent.includes(t), `seed ${seed}`, { timeout: 60000 });
    await sleep(1500);
  };
  const chip = async (box, text) => { await page.locator(`#${box} .chip`, { hasText: text }).first().click(); await sleep(400); };
  const results = [];
  try {
    await page.goto('http://127.0.0.1:8765/');
    await page.waitForFunction(() => document.querySelector('#connText').textContent === 'connected', null, { timeout: 30000 });
    await page.waitForFunction(() => document.querySelectorAll('.trial').length > 0, null, { timeout: 30000 });
    await sleep(1200);
    if (await page.isEnabled('#stop')) { await page.click('#stop'); await sleep(3000); }
    if (scenario === 'layout') { await loadTrial(1); await page.screenshot({ path: '/out/layout.png' }); }
    if (scenario === 'benchmark-success') {
      await step('Benchmark trial #0001 · nominal', 'G0 benchmark, the exact trial G2 was evaluated on');
      await loadTrial(1); mark('run'); await page.click('#start'); results.push(await ended());
    }
    if (scenario === 'benchmark-failure') {
      await step('Benchmark trial #0310 · five distractors', 'A4 recorded a failure here: it picked up the wrong object');
      await loadTrial(310); mark('run'); await page.click('#start'); results.push(await ended());
    }
    if (scenario === 'disturbance-recovery') {
      await step('Benchmark trial #0006 · disturbance: drop', 'the gripper is forced open mid-carry; can G2 recover?');
      await loadTrial(6); mark('run'); await page.click('#start'); results.push(await ended());
    }
    if (scenario === 'chained-tasks') {
      await step('Random scene · seed 42', "drawn from G1's generator: new layout, training-distribution look");
      await draw(42); await chip('objChips', 'can'); await chip('binChips', 'blue');
      mark('run'); await page.click('#start'); results.push(await ended());
      await step('Second instruction from the end state', 'the can stays in the blue bin; now the cereal');
      await chip('objChips', 'cereal'); await chip('binChips', 'orange'); mark('run'); await page.click('#send'); results.push(await ended());
    }
    if (scenario === 'language-probe') {
      await step('Language probe · seed 42', 'trained template wording first');
      await draw(42); await chip('objChips', 'can'); await chip('binChips', 'blue');
      mark('run'); await page.click('#start'); results.push(await ended());
      await step('Same scene, untrained wording', 'free text, sent to the policy unchanged');
      await draw(42); await page.click('#modeRaw'); await sleep(400); await chip('objChips', 'can'); await chip('binChips', 'blue');
      await page.locator('#rawText').pressSequentially('grab the red can and drop it into the blue box', { delay: 35 });
      await sleep(600); mark('run'); await page.click('#start'); results.push(await ended(260000));
    }
  } catch (e) { console.log('FAILED', e.message); }
  finally {
    console.log('RESULTS', JSON.stringify(results)); console.log('MARKS', JSON.stringify(marks));
    const video = page.video();
    await context.close();
    if (video) console.log('VIDEO', await video.path());
    await browser.close();
  }
})();

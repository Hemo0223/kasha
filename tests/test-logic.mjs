// 사용법:  node tests/test-logic.mjs static/mahjong.html
// HTML 안의 "// @logic-start" ~ "// @logic-end" 구간만 잘라 Node에서 실행합니다.
// 모두 통과하면 종료 코드 0, 하나라도 실패하면 1 (GitHub Actions에서 그대로 사용)
import { readFileSync } from 'node:fs';

const file = process.argv[2] ?? 'static/mahjong.html';
const html = readFileSync(file, 'utf8');
const match = html.match(/\/\/ @logic-start\n([\s\S]*?)\/\/ @logic-end/);
if (!match) {
    console.error('로직 구간 표시(@logic-start / @logic-end)를 찾지 못했습니다.');
    process.exit(2);
}

const { runSelfTests } = new Function(`${match[1]}\nreturn { runSelfTests };`)();
const t0 = performance.now();
const results = runSelfTests();
const ms = Math.round(performance.now() - t0);

for (const r of results) {
    console.log(`${r.pass ? '✅' : '❌'} ${r.name}${r.detail ? `  (${r.detail})` : ''}`);
}
const failed = results.filter(r => !r.pass).length;
console.log(`\n총 ${results.length}개 중 ${results.length - failed}개 통과 (${ms}ms)`);
process.exit(failed ? 1 : 0);

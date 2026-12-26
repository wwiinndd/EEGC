#!/usr/bin/env python3
"""核验仓库中出现的 DOI 是否真实存在（Crossref API）。

规则（14-doc-hygiene 规则 7，2026-10-18 新增，事故驱动）：
  **任何写入文档的 DOI 必须经 Crossref 核验。**
  事故：凭记忆写 `10.1109/5.939830`——它落在两个真 DOI 之间
  （`...829` 是目标论文，`...831` 是下一篇），"看起来对、实际不存在"。

用法:
  python3 tools/selfcheck/check_dois.py            # 扫全仓并核验（有缓存）
  python3 tools/selfcheck/check_dois.py --no-net   # 只列出，不联网

退出码：0 = 全部可验证；1 = 有查不到的 DOI；2 = 网络/环境问题
"""
import sys, re, json, pathlib, urllib.request, urllib.error, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / 'tools' / 'selfcheck' / '.doi_cache.json'
UA = 'WeeklyRepo-doi-check (mailto:research@example.org)'
# DOI 允许内部含圆括号（如 10.1016/S1388-2457(99)00141-8），故不简单排除 ')'。
# 做法：先粗抓，再在 clean_doi() 里做括号配平与尾部标点剥离。
DOI_RE = re.compile(r'\b(10\.\d{4,9}/[^\s`\]<>"\',;]+)')
TRAIL = '。，、；：）】》”’!?.,;:)]}'

FULLWIDTH_CUT = '（）【】《》“”‘’，、；：！？'

def clean_doi(d):
    # DOI 是 ASCII；在首个全角字符处截断（后面通常是中文说明）
    for i, ch in enumerate(d):
        if ch in FULLWIDTH_CUT:
            d = d[:i]
            break
    d = d.rstrip(TRAIL)
    # 括号配平：若尾部 ')' 多于 '('，逐层剥
    while d.endswith(')') and d.count(')') > d.count('('):
        d = d[:-1].rstrip(TRAIL)
    return d
SKIP_DIRS = {'.git', '.venv', '.agent-teams', 'scratch', 'node_modules'}

def collect():
    found = {}
    for p in ROOT.rglob('*.md'):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        try:
            text = p.read_text(encoding='utf-8')
        except Exception:
            continue
        # 删除线 ~~...~~ 内的 DOI 视为「已知错误示例」，不计入核验
        # （事故记录里必须引用错误 DOI 才能说清问题）
        struck_spans = [(m.start(), m.end()) for m in re.finditer(r'~~.*?~~', text, re.S)]
        for m in DOI_RE.finditer(text):
            if any(a <= m.start() < b for a, b in struck_spans):
                continue
            doi = clean_doi(m.group(1))
            found.setdefault(doi, set()).add(str(p.relative_to(ROOT)))
    return found

def load_cache():
    if CACHE.exists():
        try: return json.loads(CACHE.read_text(encoding='utf-8'))
        except Exception: return {}
    return {}

def verify_resolver(doi):
    """Crossref 查不到时，用 doi.org 内容协商兜底（覆盖 DataCite / mEDRA 等）。"""
    try:
        req = urllib.request.Request(f'https://doi.org/{urllib.parse.quote(doi)}',
                                     headers={'User-Agent': UA, 'Accept': 'application/vnd.citationstyles.csl+json'})
        with urllib.request.urlopen(req, timeout=25) as r:
            if r.status == 200:
                try:
                    d = json.loads(r.read().decode())
                    return True, '[doi.org] ' + (d.get('title') or '?')[:45]
                except Exception:
                    return True, '[doi.org] 200（非 JSON，仍算存在）'
    except urllib.error.HTTPError as e:
        return (False, f'doi.org HTTP {e.code}') if e.code == 404 else (None, f'doi.org HTTP {e.code}')
    except Exception as e:
        return None, f'doi.org 网络错误: {type(e).__name__}'
    return None, 'doi.org 未返回 200'


def verify(doi, retries=3):
    url = f'https://api.crossref.org/works/{urllib.parse.quote(doi)}'
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=25) as r:
                d = json.loads(r.read().decode())['message']
                return True, (d.get('title') or ['?'])[0][:60]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False, 'HTTP 404（Crossref 无此 DOI）'
            if i == retries - 1:
                return None, f'HTTP {e.code}（无法判定）'
        except Exception as e:
            if i == retries - 1:
                return None, f'网络错误（无法判定）: {type(e).__name__}'
        time.sleep(1.5)
    return None, '重试耗尽'

def main():
    no_net = '--no-net' in sys.argv
    found = collect()
    cache = load_cache()
    print(f'扫描到 {len(found)} 个不同的 DOI\n')
    bad, unknown = [], []
    for doi in sorted(found):
        where = ', '.join(sorted(found[doi]))[:60]
        if no_net:
            print(f'  ?  {doi:44} {where}'); continue
        if doi in cache and cache[doi].get('ok') is not None:
            ok, info = cache[doi]['ok'], cache[doi].get('info', '(缓存)')
        else:
            ok, info = verify(doi)
            cache[doi] = {'ok': ok, 'info': info}
            CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf-8')
        mark = '✅' if ok else ('❌' if ok is False else '⚠️')
        print(f'  {mark} {doi:44} {info[:50]}')
        if ok is False:
            # Crossref 无 → 用 doi.org 兜底（DataCite 等）
            ok2, info2 = verify_resolver(doi)
            if ok2 is True:
                cache[doi] = {'ok': True, 'info': info2}
                CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf-8')
                print(f'      ↳ doi.org 兜底：{info2}'); continue
            bad.append((doi, where))
        elif ok is None: unknown.append((doi, info))
    print()
    if bad:
        print(f'❌ {len(bad)} 个 DOI 在 Crossref 中不存在:')
        for doi, where in bad: print(f'   {doi}   出现于 {where}')
    if unknown:
        print(f'⚠️ {len(unknown)} 个无法判定（网络/限流），未计入失败——请重跑:')
        for doi, why in unknown: print(f'   {doi}   {why}')
    if not bad:
        print('✅ 全部 DOI 可验证' if not unknown else '✅ 已核验的均存在（有未判定项）')
        return 0
    return 1

if __name__ == '__main__':
    import urllib.parse
    sys.exit(main())

#!/usr/bin/env python3
"""从 screening_log.jsonl 计算七级漏斗 + 转化率 + 工作量。纯标准库。"""
import json, collections, pathlib

HERE = pathlib.Path(__file__).parent

def load_jsonl(p):
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]

def main():
    queries   = load_jsonl(HERE/'queries.jsonl')
    screening = load_jsonl(HERE/'screening_log.jsonl')
    cands     = load_jsonl(HERE/'candidates.jsonl')

    # 逐级计数
    n_queries = len(queries)
    n_hits    = sum(q.get('n_hits', 0) for q in queries)
    n_browsed = len(screening)
    # 查看：level 至少 examined
    ORDER = {'browsed':1,'examined':2,'fulltext':3,'verified':4}
    n_examined = sum(1 for s in screening if ORDER.get(s.get('level'),0) >= 2)
    n_fulltext = sum(1 for s in screening if ORDER.get(s.get('level'),0) >= 3)
    n_verified = sum(1 for s in screening if ORDER.get(s.get('level'),0) >= 4)

    # 决策分类
    dec = collections.Counter(s.get('decision') for s in screening)
    reasons = collections.Counter(s.get('reason_code') for s in screening if s.get('reason_code'))

    # ⭐ 无关数据（噪音）—— 与"相关但不合格"区分
    n_off_topic = dec.get('off_topic', 0)
    n_defer     = dec.get('defer', 0)
    n_need_man  = dec.get('need_manual', 0)
    n_extract   = dec.get('extract', 0)
    n_candidates = len(cands)
    n_admitted   = sum(1 for c in cands if str(c.get('screen','')).startswith('admit'))
    n_cond       = sum(1 for c in cands if c.get('screen') == 'admit_conditional')
    n_rejected   = sum(1 for c in cands if c.get('screen') == 'reject')

    def pct(a, b):
        return f'{a/b*100:.1f}%' if b else 'n/a'

    print('=' * 62)
    print('七级漏斗（18 §4bis）')
    print('=' * 62)
    rows = [
        ('① 检索次数',  n_queries),
        ('② 命中',      n_hits),
        ('③ 粗略浏览',  n_browsed),
        ('④ 查看',      n_examined),
        ('⑤ 取得全文',  n_fulltext),
        ('⑥ 查证命中',  n_verified),
        ('⑦ 候选',      n_candidates),
        ('⑧ 固化',      n_admitted),
    ]
    prev = None
    for i, (name, v) in enumerate(rows):
        # ② 命中是 ① 的函数（每次命中 N 条），不是 1:1 转化，故不算比率
        if i == 0:
            print(f'  {name:12} {v:>5}   （起点：平均每次检索命中 '
                  f'{n_hits/n_queries:.1f} 条，见 ②）' if n_queries else f'  {name:12} {v:>5}')
        elif i == 1:
            print(f'  {name:12} {v:>5}   （= ① × 平均命中数；不是转化率）')
        elif i == 6:  # ⑦ 候选：一个源可产出多条规则
            print(f'  {name:12} {v:>5}   产出 {v/prev:.1f} 条/源' if prev else f'  {name:12} {v:>5}')
        else:
            step = f'  本步转化 {pct(v, prev):>6}' if prev else ''
            keep = f'  相对②命中 {pct(v, n_hits):>6}' if n_hits else ''
            print(f'  {name:12} {v:>5}{step}{keep}')
        prev = v

    # ===== 链接级统计（用户要求纳入范畴）=====
    links = load_jsonl(HERE/'links.jsonl')
    n_links_seen = len(links)
    n_links_opened = sum(1 for l in links if l.get('opened'))
    n_links_dl = sum(1 for l in links if l.get('downloaded'))
    dom = collections.Counter(l.get('domain','?') for l in links)

    print()
    print('=' * 62)
    print('链接级统计（搜索返回 → 实际打开 → 实际取到字节）')
    print('=' * 62)
    print(f'  搜索调用（web_search）        {n_queries:>3}')
    print(f'  返回结果条数（含跨查询重复）   {n_hits:>3}')
    print(f'  去重后我实际看到的链接         {n_links_seen:>3}'
          f'   去重率 {pct(n_links_seen, n_hits)}')
    print(f'  ├─ 实际打开过                 {n_links_opened:>3}'
          f'   打开率 {pct(n_links_opened, n_links_seen)}')
    print(f'  └─ 成功取到字节               {n_links_dl:>3}'
          f'   取到率 {pct(n_links_dl, n_links_seen)}')
    print()
    print('  按域名分布（前 5）：')
    for d, c in dom.most_common(5):
        print(f'    {d:34} {c:>3}')

    print()
    print('=' * 62)
    print('筛选结果分类（S-001…S-%03d）' % n_browsed)
    print('=' * 62)
    print(f'  ① 无关数据（噪音，快速剔除）  {n_off_topic:>3}  ({pct(n_off_topic, n_browsed)})')
    print(f'  ② 相关但暂缓（需全文/二手）  {n_defer:>3}  ({pct(n_defer, n_browsed)})')
    print(f'  ③ 需人工获取（付费墙）        {n_need_man:>3}  ({pct(n_need_man, n_browsed)})')
    print(f'  ④ 提取成功（产出候选）        {n_extract:>3}  ({pct(n_extract, n_browsed)})')
    print()
    print(f'  候选裁决：入库 {n_admitted}（其中条件入库 {n_cond}）／ 拒绝 {n_rejected}')
    print()
    print('  ⭐ 有效命中率（非噪音）= '
          f'{pct(n_browsed - n_off_topic, n_browsed)}')
    print('  ⭐ 噪音率 = ' + pct(n_off_topic, n_browsed))
    print('  ⭐ 全文获取率（浏览→全文）= ' + pct(n_fulltext, n_browsed))
    print('  ⭐ 最终入库率（浏览→固化）= ' + pct(n_admitted, n_browsed))

    print()
    print('=' * 62)
    print('拒绝理由分布（按 18 §4bis.3 的固定枚举）')
    print('=' * 62)
    for k, v in reasons.most_common():
        print(f'  {k:22} {v:>3}')

    # 写回
    out = {
        'schema': 'funnel/v2', 'computed_at': 'auto',
        'n_queries': n_queries, 'n_hits': n_hits, 'n_browsed': n_browsed,
        'n_examined': n_examined, 'n_fulltext': n_fulltext,
        'n_verified': n_verified, 'n_candidates': n_candidates, 'n_admitted': n_admitted,
        'n_off_topic': n_off_topic, 'n_defer': n_defer,
        'n_need_manual': n_need_man, 'n_extract': n_extract,
        'n_links_seen': n_links_seen, 'n_links_opened': n_links_opened, 'n_links_downloaded': n_links_dl,
        'rejection_reasons': dict(reasons),
        'ratios': {
            'signal_rate': round((n_browsed-n_off_topic)/n_browsed, 4) if n_browsed else None,
            'noise_rate': round(n_off_topic/n_browsed, 4) if n_browsed else None,
            'fulltext_rate': round(n_fulltext/n_browsed, 4) if n_browsed else None,
            'admit_rate': round(n_admitted/n_browsed, 4) if n_browsed else None,
            'link_open_rate': round(n_links_opened/n_links_seen, 4) if n_links_seen else None,
            'link_fetch_rate': round(n_links_dl/n_links_seen, 4) if n_links_seen else None,
        },
    }
    (HERE/'funnel.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    # ===== 生成人类可读的单一报告 =====
    md = []
    A = md.append
    A('# 先验知识检索 · 统计报告')
    A('')
    A('> **本文件由 `rules/sources/funnel.py` 自动生成，请勿手改。**')
    A('> 复跑：`python3 rules/sources/funnel.py`')
    A('>')
    A('> 所有数字的来源：`queries.jsonl` / `links.jsonl` / `screening_log.jsonl` / `candidates.jsonl`')
    A('')
    A('## 1. 七级漏斗')
    A('')
    A('| 级 | 数 | 转化 |')
    A('|---|---|---|')
    names = ['① 检索次数','② 命中','③ 粗略浏览','④ 查看','⑤ 取得全文',
             '⑥ 查证命中','⑦ 候选','⑧ 固化']
    vals = [n_queries, n_hits, n_browsed, n_examined, n_fulltext,
            n_verified, n_candidates, n_admitted]
    for i,(nm,v) in enumerate(zip(names, vals)):
        if i == 0: tr = f'平均每次命中 {n_hits/n_queries:.1f} 条' if n_queries else '—'
        elif i == 1: tr = '—'
        elif i == 6: tr = f'产出 {v/prev:.1f} 条/源' if prev else '—'
        else: tr = pct(v, prev) if prev else '—'
        A(f'| {nm} | **{v}** | {tr} |')
        prev = v
    A('')
    A('## 2. 链接级统计（看到 → 打开 → 取到字节）')
    A('')
    A('| 指标 | 数 | 比率 |')
    A('|---|---|---|')
    A(f'| 去重后实际看到的链接 | **{n_links_seen}** | — |')
    A(f'| 实际打开过 | **{n_links_opened}** | 打开率 {pct(n_links_opened, n_links_seen)} |')
    A(f'| 成功取到字节 | **{n_links_dl}** | 取到率 {pct(n_links_dl, n_links_seen)} |')
    A('')
    A(f'返回结果含跨查询重复共 {n_hits} 条 → 去重后 {n_links_seen} 条（去重率 {pct(n_links_seen, n_hits)}）')
    A('')
    A('### 按域名分布')
    A('')
    A('| 域名 | 条数 |')
    A('|---|---|')
    for d, c in dom.most_common():
        A(f'| `{d}` | {c} |')
    A('')
    A('## 3. 筛选结果分类')
    A('')
    A('| 分类 | 数 | 占比 |')
    A('|---|---|---|')
    A(f'| **无关数据（噪音）** | **{n_off_topic}** | **{pct(n_off_topic, n_browsed)}** |')
    A(f'| 相关但暂缓 | {n_defer} | {pct(n_defer, n_browsed)} |')
    A(f'| 需人工获取（付费墙） | {n_need_man} | {pct(n_need_man, n_browsed)} |')
    A(f'| 提取成功 | {n_extract} | {pct(n_extract, n_browsed)} |')
    A('')
    A('## 4. 关键比率')
    A('')
    A('| 比率 | 值 | 含义 |')
    A('|---|---|---|')
    A(f'| 噪音率 | **{pct(n_off_topic, n_browsed)}** | 检索质量（越低越好） |')
    A(f'| 有效命中率 | {pct(n_browsed-n_off_topic, n_browsed)} | 与噪音率互补 |')
    A(f'| 全文获取率 | {pct(n_fulltext, n_browsed)} | **可及性瓶颈** |')
    A(f'| 入库率 | **{pct(n_admitted, n_browsed)}** | 转成可用先验的比例 |')
    A(f'| 链接打开率 | {pct(n_links_opened, n_links_seen)} | 筛选效率 |')
    A(f'| 链接取到率 | {pct(n_links_dl, n_links_seen)} | 可及性瓶颈（更细） |')
    A('')
    A('## 5. 候选与裁决')
    A('')
    A(f'- 候选 **{n_candidates}** 条 → 入库 **{n_admitted}**（其中条件入库 **{n_cond}**）／ 拒绝 **{n_rejected}**')
    A('')
    if reasons:
        A('### 拒绝理由分布')
        A('')
        A('| 代码 | 数 |')
        A('|---|---|')
        for k, v in reasons.most_common():
            A(f'| `{k}` | {v} |')
        A('')
    A('## 6. 文件位置')
    A('')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `rules/sources/queries.jsonl` | 每次检索的逐字记录 |')
    A('| `rules/sources/links.jsonl` | **链接级**记录（看到/打开/取到） |')
    A('| `rules/sources/screening_log.jsonl` | 逐条筛选（四类 decision） |')
    A('| `rules/sources/candidates.jsonl` | 候选规则 + 裁决 |')
    A('| `rules/sources/funnel.json` | 机器可读的汇总 |')
    A('| `rules/K0-rules.yaml` | **K0 规则库**（已入库的规则） |')
    A('')
    (HERE.parent/'STATS.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    print(f'  → 已写 {HERE/"funnel.json"}')
    print(f'  → 已写 {HERE.parent/"STATS.md"}（人类可读报告）')

if __name__ == '__main__':
    main()

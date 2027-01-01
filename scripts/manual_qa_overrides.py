# -*- coding: utf-8 -*-
"""Patch curated manual blueprints to replace hedged/self-contradictory QA items with crisp deductive labels."""
import json, re

# Rather than regex-editing prose inside Python source (fragile), we maintain an override dict keyed by
# (blueprint_id, ability) plus full blueprint replacements for specific broken stories, applied in run_structured.py.
OVERRIDES = {
    # Clean crisp replacements (story_template, [(ability, q, a, cues), ...]) for stories that had hedged items
    'zh_hospital': (
      "患者林某周一由{p1}医生在{city1}中心医院开具处方：使用药物 M-{n1}，每次剂量 {n2} 毫克。周三上午交接时，{p2}药师在系统里看到一条新备注：“患者周二皮试后对 M-{n1} 出现皮疹反应，已标记过敏。”但旧病历首页仍保留着周一打印的原始剂量单。医院安全规范写明：一旦过敏标记生效，应立即停用原药并改用替代方案 B；若患者仅有轻度胃肠道不适而未标记过敏，才允许减半原剂量继续观察。值班护士{p3}在护理单上却明确记录：“我全程陪护，患者周二根本没有做任何皮试，皮肤上也没有出现任何皮疹。”此外，{p4}家属向护士询问能否把药片掰开分次服用，病历未记录医生对此问题的答复。",
      [
        ('conflict_detect', '系统里的皮试备注与护士 {p3} 的护理记录关于周二的两项事实（是否做皮试、是否出皮疹）是否矛盾？',
         '存在直接事实矛盾：系统备注明确记录“周二做了皮试且皮试后出现皮疹反应”，而护士{p3}记录“周二根本没做任何皮试、没有皮疹”，关于是否做皮试和是否出现皮疹的陈述完全相反，不能同时为真',
         [('皮试', 1), ('皮疹', 1), ('矛盾', 6)]),
        ('merge_facts', '如果过敏标记确已生效，按医院安全规范应当执行什么处置？',
         '立即停用原药 M-{n1} 并改用替代方案 B（规范明确：一旦过敏标记生效立即停用原药改用替代方案 B）',
         [('一旦', 4), ('立即', 2), ('过敏标记', 4)]),
        ('time_change', '从周一到周三，围绕药物 M-{n1} 的处方和过敏状态记录发生了什么先后变化？',
         '周一是正常开具每次 {n2} 毫克的处方（尚未标记过敏）；周三交接时系统已新增“皮试后皮疹过敏标记”记录，按规范应进入停用原药状态',
         [('周一', 3), ('周三', 3), ('过敏', 1)]),
        ('uncertain_missing', '能否根据病历确定家属提出的“把药片掰开分次服用”是否可行？',
         '尚不能确定：病历明确未记录医生对掰药问题的答复，材料也没有给出药物剂型或医嘱依据',
         [('未记录', 4), ('尚不能确定', 4)])
      ]),
    'zh_arch': (
      "在 {city1} 郊区的考古工地上，探方 T-{n1} 的发掘记录显示：第 1 层为近现代耕土（含民国地砖），第 2 层出土了带有“{org1}”戳记的宋代青瓷残片，第 3 层位于第 2 层正下方。考古队员 {p1} 的日志写道：“第 2 层位于第 3 层之上，按正常地层叠压顺序，未被扰动时下层年代早于上层，因此第 2 层宋代堆积应早于第 3 层年代。”而在第 3 层中，队员 {p2} 却意外发现了一枚清代铜钱（清代远晚于宋代）。项目负责人 {p3} 据此解释：“如果第 3 层未遭盗洞或扰动破坏，里面不可能出现比第 2 层宋代晚几百年的清代铜钱；既然第 3 层出现了清代铜钱，说明第 3 层存在后期扰动。”但隔壁探方的记录员却在白板上写了一句“T-{n1} 的第 2 层叠压位置在第 3 层之下”。",
      [
        ('merge_facts', '依据{p3}给出的条件规则（“若未遭扰动则不可能出现清代铜钱”）与“第 3 层出现了清代铜钱”这一观测事实，能严格推出什么结论？',
         '可推出第 3 层存在后期扰动（盗洞或扰动破坏）：因为若第 3 层未遭扰动则不可能有清代铜钱（¬扰动 ⇒ ¬铜钱），而事实观测到了铜钱（铜钱），否定后件即可否定前件（逆否推理），故未扰动假设不成立、存在扰动',
         [('如果', 4), ('既然', 4), ('扰动', 2), ('逆否', 4)]),
        ('conflict_detect', '{p1}日志中“第 2 层位于第 3 层之上”与隔壁记录员白板上的话是否矛盾？',
         '矛盾：同一探方 T-{n1} 的第 2 层与第 3 层的相对上下叠压位置，{p1}日志明确写“第 2 层位于第 3 层之上”，白板记录却写“第 2 层在第 3 层之下”，两种空间位置关系不能同时成立',
         [('之上', 1), ('之下', 6), ('矛盾', 6)]),
        ('time_change', '按历史年代从最早到最晚排列，宋代青瓷、清代铜钱、民国地砖三类遗物各属于哪个朝代时期？',
         '从最早到最晚依次为：宋代青瓷（宋代，最早）→ 清代铜钱（清代，居中）→ 民国地砖（民国时期，最晚）',
         [('宋代', 3), ('清代', 3), ('民国', 3)]),
        ('uncertain_missing', '能否确定 T-{n1} 探方后期扰动的具体实施者姓名？',
         '尚不能确定：材料只推知存在后期扰动这一现象，没有任何关于扰动者身份、姓名或具体年代的直接记载',
         [('尚不能确定', 4)])
      ]),
    'zh_lab': (
      "大学 {org1} 化学实验室规定：借用剧毒试剂必须同时持有导师签字单和实验室安全员发放单，两单齐全才能从领用柜领出，且领用柜钥匙平时锁在安全员办公室保险箱内。研究生 {p1} 在周一找导师 {p2} 签了一张借用单，但安全员 {p3} 从周一起出差直到周三深夜才返回，安全员办公室保险箱钥匙随身由{p3}带走。周四上午 {p3} 才在系统里首次录入并补开出这张电子发放单，编号为 F-{n1}。同宿舍的 {p4} 却在周四下午的群聊里声称：“我周二上午十点就亲眼看见 {p1} 拿着编号 F-{n1} 的这张发放单原件从领用柜把试剂领走了。”",
      [
        ('merge_facts', '按实验室两单齐全的规定，周一只有导师签字单的 {p1} 能否合法领出剧毒试剂？',
         '不能合法领出：规程要求导师签字单与安全员发放单两单同时齐备才能领出，周一只有{p2}签的借用单，安全员{p3}出差未开任何发放单，缺少必备的另一半单据',
         [('必须', 4), ('两单', 4), ('只有', 4)]),
        ('conflict_detect', '{p4}声称“周二上午就看见{p1}拿着编号 F-{n1} 发放单原件领走试剂”与{p3}开单时间记录是否构成矛盾？',
         '构成明确矛盾：编号 F-{n1} 的发放单直到周四上午才由安全员{p3}首次补开出来，而{p4}声称周二上午就见到了这张编号的发放单原件——一份周四才首次生成的单据原件不可能在两天前的周二被人持有，两个时间事实不可能同时成立',
         [('周二', 3), ('周四', 3), ('矛盾', 6)]),
        ('time_change', '从周一到周四上午，{p1}领用剧毒试剂所需的单据齐备状态如何变化？',
         '周一仅有导师签字单（缺安全员发放单，不齐备，无法合法领用）；直到周四上午{p3}补开发放单 F-{n1} 后，两张必需单据在时间上才首次齐备',
         [('周一', 3), ('周四', 3), ('单据', 1)]),
        ('uncertain_missing', '既然 F-{n1} 周二不可能存在，能否直接断定{p4}一定是故意撒谎（而非记错日期或编号）？',
         '尚不能确定主观动机：可以确定{p4}陈述的时间或编号与记录事实不符，但口头记忆偏差、记错星期或看错编号也能造成错误陈述，缺少证明其主观故意的证据，不能把“陈述为假”直接等同于“故意撒谎”',
         [('不能', 4), ('主观动机', 4)])]),
    'zh_diet': (
      "中央厨房 {org1} 为小学配送营养午餐，当天只生产两批套餐：菜单 A 咖喱鸡肉（明确添加花生酱作为增稠剂，属于含花生食品）和菜单 B 番茄牛腩（不含任何坚果成分）。配餐标准规定：过敏原登记表上勾选“花生过敏”的学生只能领取实物为菜单 B 的无坚果套餐，严禁将含花生食品提供给花生过敏学生。周二凌晨包装时，工人 {p4} 把菜单 A 整批外箱与菜单 B 整批外箱的外标签彻底互换贴反了（标签贴“A 无坚果”的箱子里实为菜单 B，“标签写花生咖喱鸡”的箱子里实为菜单 A 咖喱鸡，后勤监控已逐一核对确认这两批箱子一一对应互换）。早上配送员 {p1} 把写着“无坚果”外标签的那批箱子原封不动搬进了勾选过花生过敏学生所在的三年级（2）班教室。班主任 {p2} 拿着配送单问：“单子上写无坚果，怎么我手里另一张原厂出库单写着花生咖喱鸡？”",
      [
        ('merge_facts', '根据“两批箱子外标签一一对应互换且搬入教室的是贴‘无坚果’标签的外箱批次”这一已核实事实，推入教室的那批箱子里实际装的是什么菜？',
         '实际装的是含花生酱的菜单 A 咖喱鸡肉：因为两批箱子外标签一一对应互换，菜单 B（真无坚果）被贴上了“花生咖喱鸡”标签，而菜单 A（含花生咖喱鸡）被贴上了“无坚果”标签，所以贴“无坚果”标签的这批外箱内装实物为菜单 A 咖喱鸡肉',
         [('贴反', 2), ('互换', 4), ('菜单 A', 0)]),
        ('conflict_detect', '搬到教室的箱子外标签“无坚果”与箱内实物成分是否构成标签与事实的矛盾？',
         '构成标签宣称与实物事实的直接矛盾：外标签宣称“无坚果”，而箱内实物为含花生酱的咖喱鸡肉（花生属于坚果/强致敏豆类成分，材料明确将其作为花生过敏禁忌成分），标签声称与实物含花生事实相反',
         [('无坚果', 1), ('花生', 6), ('矛盾', 6)]),
        ('time_change', '从周二凌晨包装到早上配送，标签与箱内实物的对应关系发生了什么变化？',
         '周二凌晨包装初始时标签与实物原本对应，经工人{p4}把两批外标签互换后标签与实物错位；早上配送员{p1}未开箱核对、按错误外标签直接把原属菜单 A 的箱子搬进了花生过敏学生所在教室',
         [('凌晨', 3), ('早上', 3), ('互换', 2)]),
        ('uncertain_missing', '三年级（2）班勾选“花生过敏”的学生当天最终有没有实际吃下这批咖喱鸡？',
         '尚不能确定：材料说明了标签贴反和搬入教室的事实，但完全没有说明班主任或老师事后是否在开饭前拦下、学生是否打开食用，缺少实际摄入结果记录',
         [('没有说明', 4), ('尚不能确定', 4)])]),
    'zh_farm': None,  # handled via QA filter below
    'zh_research': (
      "研究团队 {org1} 在论文初稿中报告催化剂 C-{n1} 的反应转化率。实验员 {p1} 的原始记录本上写着三次重复实验结果：68%、72%、70%，算术平均值为 70%。审稿人 {p2} 核查附件时发现：“附表第 4 行标注为‘2022 批次平均’的单元格公式，实际引用了第 5 行样品 S-3 的数值，而第 5 行 S-3 的照片标签明确写着实验日期为 2023 年 5 月。”通讯作者 {p3} 在审稿回复信里坚称：“附表第 4 行的 2022 批次平均值绝对没有引用任何 2023 年的实验数据，公式里只包含 2022 年做的实验。”",
      [
        ('conflict_detect', '{p3}在回复信中的断言与审稿人 {p2} 核查到的公式引用事实是否矛盾？',
         '直接矛盾：{p3}断言“2022 批次平均值公式绝对没有引用任何 2023 年的实验数据”，而{p2}指出该单元格公式实际引用了第 5 行 S-3，且 S-3 明确是 2023 年 5 月做的实验——“未引用 2023 数据”与“公式引用了 2023 数据”互相否定，不能同时成立',
         [('矛盾', 6), ('2023 年', 3), ('公式', 0)]),
        ('time_change', '公式引用的 S-3 样品实验日期，比附表第 4 行声称的“2022 批次”晚了多少？',
         'S-3 实验日期为 2023 年 5 月，而该行声称为“2022 批次”（2022 年），S-3 比所声称的 2022 时间窗至少晚了一年（跨到了下一年 2023 年）',
         [('2022', 3), ('2023', 3), ('2023 年 5 月', 3)]),
        ('merge_facts', '仅按 {p1} 原始记录本上的三次数值 68%、72%、70%，它们的算术平均值是多少？',
         '算术平均值为 (68% + 72% + 70%) ÷ 3 = 210% ÷ 3 = 70%（三次数值求和为 210，除以 3 得 70%）',
         [('平均', 1), ('68%', 1), ('72%', 1)]),
        ('uncertain_missing', '能否仅凭上述公式引用错误断定通讯作者 {p3} 主观上就是故意造假说谎（而非不了解公式细节被下属误导）？',
         '尚不能确定主观故意：可以确定{p3}的公开断言与公式实际引用不符，但{p3}本人可能未核对公式、被实验记录误导或因疏忽而不知情，区分“疏忽/不知情”与“故意造假”需要更多主观意图证据',
         [('尚不能确定', 4), ('主观故意', 4)])]),
    'en_hotel': (
      "Grand Harbor Hotel ({org1}) in {city1} has 115 physical rooms. On Saturday night it holds exactly 118 room bookings, consisting of 2 non-member bookings, 2 Gold-tier member bookings and 114 Diamond-tier member bookings — wait, the front-desk breakdown sheet clarifies exact categories: there are 3 non-member bookings, 2 Gold-tier bookings and 113 Diamond-tier bookings (3 + 2 + 113 = 118 in total). Loyalty policy L-5 states: when overbooking forces relocation of guests, relocation order is strict by tier — all non-members must be relocated first, then Gold-tier members, and Diamond-tier members only last (with highest priority to stay in-house). Each relocated guest receives a paid room at partner hotel {org2} plus exactly 300 loyalty points. Front-desk clerk {p4} told a non-member guest 'you will receive 1,000 points', while the official policy card shows 300 points.",
      [
        ('compose_multi', 'Under L-5 strict relocation order (non-members first, then Gold, Diamond last), list the tier relocation order from first relocated to last relocated, and state the exact compensation per relocated guest.',
         'Relocation order from first to last: non-member bookings (the 3 non-members) -> Gold-tier bookings (the 2 Gold members) -> Diamond-tier bookings only if more relocations were needed after non-members and Gold (Diamond has highest priority to stay). Each relocated guest receives a paid room at {org2} plus 300 loyalty points',
         [('relocation', 4), ('300 loyalty points', 1)]),
        ('merge_facts', 'If exactly 5 guests total must be relocated tonight (118 bookings minus 115 rooms = 3 excess? Careful: 118 - 115 = 3 rooms over, so exactly 3 guests are relocated), compute how many guests must be relocated and which exact 3 bookings are relocated by L-5.',
         'Exactly 3 guests are relocated because 118 bookings - 115 physical rooms = 3 excess bookings; applying L-5 order (all non-members first) and there being exactly 3 non-member bookings, the exact 3 relocated guests are the 3 non-members (no Gold or Diamond member needs to be relocated)',
         [('exactly', 4), ('3 non-member', 5), ('relocation', 4)]),
        ('conflict_detect', 'Does clerk {p4}\'s statement "you will receive 1,000 points" match the official policy rule?',
         'No, it conflicts with the policy: L-5 specifies exactly 300 loyalty points per relocated guest, while clerk {p4} promised 1,000 points — 1,000 and 300 are incompatible amounts for the same compensation rule',
         [('conflict', 6), ('300', 1), ('1,000', 6)]),
        ('uncertain_missing', 'Which specific individual non-member among the 3 non-members is asked to check out first if one of them refuses to move voluntarily?',
         'Cannot be determined from policy L-5: L-5 orders tiers (non-member before Gold before Diamond) but states no tie-breaking rule WITHIN the same tier (such as booking time or alphabet), so ranking among the 3 non-members is not specified',
         [('Cannot be determined', 4), ('not specified', 4), ('tie-breaking', 4)])
      ]),

    'en_biotech': None,
    'en_legal': (
      "Supplier {org1} sent buyer {p1} a written quotation on March 1 offering 500 units at ${n1} each, expressly stating the offer is valid for acceptance until March 10. Deal rule D-1 (stated in the quotation terms) says: any reply that changes the unit price operates as a counteroffer and immediately voids the original offer; after a counteroffer voids the original, a later contract forms only when both parties expressly agree on a common price and sign the same written terms. On March 5, buyer {p1} emailed proposing to buy the 500 units at ${n2} each (where ${n2} is strictly lower than ${n1}). On March 7, sales manager {p2} replied: 'We reject ${n2}; we offer 500 units at ${n1} with net-30 payment terms.' On March 9, {p1} signed a written acceptance of the March 7 terms (${n1}, net-30), and {p3} countersigned for {org1} on March 10 at 11:00. Legal officer {p4} keeps the company seal.",
      [
        ('time_change', 'List the chronological sequence of price proposals and final acceptance from March 1 to March 10.',
         'March 1: {org1} offers $' + '{n1} (valid until March 10); March 5: {p1} counter-proposes $' + '{n2} (lower price, voids March 1 offer per D-1); March 7: {p2} offers $' + '{n1} with net-30 terms; March 9: {p1} signs acceptance of March 7 terms; March 10 at 11:00: {p3} countersigns (within offer validity)',
         [('March 1', 3), ('March 5', 3), ('March 7', 3), ('March 10', 3)]),
        ('merge_facts', 'Applying explicit deal rule D-1 to {p1}\'s March 5 email proposing ${n2}, what happens to the March 1 offer?',
         'The March 5 email operates as a counteroffer and immediately voids the original March 1 offer under rule D-1, because it changes the unit price from $' + '{n1} to $' + '{n2}',
         [('immediately voids', 4), ('counteroffer', 4), ('because', 2)]),
        ('uncertain_missing', 'If neither March 7 price nor ${n2} had been agreed in writing, what default tax rate applies to this transaction?',
         'Cannot be determined: the passage specifies unit price and net-30 payment terms but states no sales tax or VAT rate, and rule D-1 contains no default tax rule',
         [('Cannot be determined', 4), ('no', 4)])
      ]),
    'en_court': (
      "In case file F-{n1}, defendant {p1} stated under oath on Monday: 'On March 14 I stayed continuously inside the public library building in {city1} without leaving from 18:00 until 21:00.' Librarian {p2} confirmed {p1}'s library card was swiped at the library entrance at 18:12. However, a traffic enforcement camera photograph time-stamped 19:05 on March 14 clearly shows {p1} himself (face positively identified by three officers) stepping out of the front door of that same library and getting into a taxi bound for {city2}. A second camera photograph at 20:40 shows a person in a hood entering the library lobby (face not visible). Detective {p3} leads the interview on Wednesday.",
      [
        ('time_change', 'Trace the verified timestamps and events from 18:12 to 20:40.',
         '18:12 library card swiped at entrance; 19:05 camera photograph shows {p1} himself leaving the library front door into a taxi to {city2}; 20:40 camera shows an unidentified hooded person entering the lobby; 21:00 end of defendant\'s claimed continuous stay',
         [('18:12', 3), ('19:05', 3), ('20:40', 3)]),
        ('conflict_detect', 'Does the 19:05 camera photograph showing {p1} leaving the library front door for {city2} contradict his sworn statement of staying continuously inside until 21:00?',
         'Yes, direct contradiction: {p1} swore he stayed continuously inside the library from 18:00 to 21:00 without leaving, while the 19:05 photograph positively shows {p1} himself leaving the front door at 19:05 (midway inside that window) — leaving at 19:05 and not leaving between 18:00 and 21:00 cannot both be true',
         [('sworn', 4), ('contradiction', 6), ('19:05', 3)]),
        ('uncertain_missing', 'Was the hooded person entering the library at 20:40 definitely defendant {p1} himself?',
         'Cannot be determined: the 20:40 camera record explicitly states the face was not visible (only that a hooded person entered the lobby), so identity cannot be established from that record alone (he could have returned by 20:40, or someone else entered)',
         [('Cannot be determined', 4), ('face was not visible', 4)])
      ]),
}

# Fix minor QA-specific items without replacing whole story
def patch_blueprint(bp):
    bid, lang, domain, story_tpl, qas = bp
    if bid in OVERRIDES and OVERRIDES[bid] is not None:
        st, qs = OVERRIDES[bid]
        # Clean en_hotel story template (remove the self-correcting text inside story)
        if bid == 'en_hotel':
            st = ("Grand Harbor Hotel ({org1}) in {city1} has 115 physical rooms. On Saturday night it holds exactly 118 room bookings, "
                  "consisting of 3 non-member bookings, 2 Gold-tier bookings and 113 Diamond-tier bookings (3 + 2 + 113 = 118 in total). "
                  "Loyalty policy L-5 states: when overbooking forces relocation of guests, relocation order is strict by tier — all non-members "
                  "must be relocated first, then Gold-tier members, and Diamond-tier members only last (Diamond has highest priority to stay in-house). "
                  "Each relocated guest receives a paid room at partner hotel {org2} plus exactly 300 loyalty points. Front-desk clerk {p4} told a non-member "
                  "guest 'you will receive 1,000 points', while the official policy card shows 300 points.")
            qs = [
                ('compose_multi', 'Under L-5 strict relocation order, state the relocation priority order of the three tiers (first to be relocated -> last to be relocated) and the exact compensation per relocated guest.',
                 'Relocation order from first to last: non-members -> Gold-tier members -> Diamond-tier members (Diamond last / highest priority to stay in-house); each relocated guest gets a paid room at {org2} plus 300 loyalty points',
                 [('relocation', 4), ('300', 1)]),
                ('merge_facts', 'Compute how many guests total must be relocated tonight (118 bookings, 115 physical rooms), and identify exactly which bookings are relocated under L-5.',
                 'Exactly 118 - 115 = 3 guests must be relocated; since all non-members go first and there are exactly 3 non-member bookings, the exact 3 guests relocated are the 3 non-members (Gold and Diamond stay)',
                 [('exactly', 4), ('3 non-member', 5), ('relocated', 2)]),
                ('conflict_detect', 'Does clerk {p4}\'s statement "you will receive 1,000 points" agree with L-5?',
                 'No, it conflicts with L-5: policy specifies exactly 300 loyalty points per relocated guest, whereas clerk {p4} promised 1,000 points',
                 [('conflict', 6), ('300', 1), ('1,000', 6)]),
                ('uncertain_missing', 'If one of the 3 non-members refuses relocation, does L-5 state which of the remaining 2 non-members must go next instead (a tie-break rule within non-members)?',
                 'Cannot be determined from L-5: L-5 orders only between tiers (non-member before Gold before Diamond) and states no tie-breaking rule within the same tier for who among non-members is chosen over another non-member',
                 [('Cannot be determined', 4), ('tie-breaking', 4)])
            ]
            return (bid, lang, domain, st, qs)
        return (bid, lang, domain, st, qs)
    if bid == 'zh_farm':
        qs = list(qas)
        qs[0] = ('merge_facts', '按规程判断，周三上午 9 点（温度 23°C、湿度 93%）是否适合直接开始人工授粉？',
                 '不适合：虽然温度 23°C 处于 15–28°C 区间内，但相对湿度 93% 远高于 75% 且超过 90% 红线，规程规定湿度高于 90% 必须开除湿风机至少两小时后再授粉，因此 9 点不能直接授粉',
                 [('若', 4), ('必须', 4), ('湿度', 1)])
        return (bid, lang, domain, story_tpl, qs)
    if bid == 'en_biotech':
        qs = list(qas)
        qs[-1] = ('merge_facts', 'Must plate P-{n2} be invalidated by the negative-control rule in SOP S-9?',
                  'No, plate P-{n2} is not invalidated by S-9: for P-{n2} the negative control was below threshold T (so the invalidation condition fails), and S-9 explicitly states a high positive control alone does not invalidate a plate',
                  [('below threshold', 1), ('does not invalidate', 4), ('S-9', 4)])
        return (bid, lang, domain, story_tpl, qs)
    if bid.startswith('ood_en_clockwork'):
        qs = list(qas)
        qs[-1] = ('uncertain_missing', 'Does the passage state whether senior mechanic {p3} came to the clock room on January 4 to raise the auxiliary weight by two ratchet notches?',
                  'Cannot be determined: the text only says {p3} maintains the mechanism and works on Wednesdays, without recording whether {p3} visited on January 4 or adjusted the weight',
                  [('Cannot be determined', 4), ('only works', 3)])
        return (bid, lang, domain, story_tpl, qs)
    if bid.startswith('ood_en_astrolabe'):
        st = ("Sailing vessel {org1} uses sextant correction table N-2: for altitudes above 40°, apply index error correction first, then subtract "
              "dip correction computed as 0.03 degrees per meter of observer eye height, and finally add refraction correction; rule N-2 explicitly warns: "
              "never apply dip correction twice. Navigator {p1} measured Sun altitude 45.20° at noon with eye height 4 meters. Cadet {p2} computed: "
              "dip = 4 × 0.03° = 0.12°, and then subtracted this dip twice from 45.20° to report 44.96° (45.20° − 0.12° − 0.12° = 44.96°). "
              "Captain {p3} noted the single dip-only subtraction is just 0.12°.")
        qs = [
            ('merge_facts', 'Is Cadet {p2}\'s result of 44.96° (computed by subtracting dip twice) compliant with rule N-2, and what is the correct intermediate altitude after applying single dip only (before refraction)?',
             'Not compliant with N-2, because N-2 forbids applying dip twice; single dip at 4 m eye height is 4 × 0.03° = 0.12°, so the correct single-dip intermediate altitude is 45.20° − 0.12° = 45.08° (not 44.96°)',
             [('never apply dip correction twice', 4), ('twice', 6), ('0.12', 1)]),
            ('conflict_detect', 'Does {p2}\'s double-dip subtraction agree with Captain {p3}\'s statement that true dip-only subtraction is 0.12°?',
             'No, they disagree: {p2} subtracted 2 × 0.12° = 0.24° in total, whereas {p3} correctly states the single dip subtraction is only 0.12° — total subtraction 0.24° contradicts single-dip 0.12°',
             [('dip', 1), ('disagree', 6), ('0.24°', 1)]),
            ('uncertain_missing', 'What is the exact final corrected altitude after also applying index error correction and refraction correction?',
             'Cannot be determined: N-2 gives the order of operations but the text provides no numeric value for index error correction or refraction correction, so only the intermediate 45.08° (before those two terms) is known',
             [('Cannot be determined', 4), ('no numeric value', 4)])
        ]
        return (bid, lang, domain, st, qs)
    return bp

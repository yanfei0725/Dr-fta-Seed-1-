# -*- coding: utf-8 -*-
"""
S3: Handcrafted manual scenario blueprints for structured relation training.
48 distinct domain stories for TRAIN (24 zh + 24 en) + 8 held-out blueprints ONLY for OOD.
Each story is natural multi-sentence prose; slot placeholders {p1},{p2},... are instantiated with
disjoint entity pools (train vs ood). No rigid single template: every story has its own domain, cast,
timeline, conflict structure, causal rules and specific hand-written Q&A with ground-truth answers.
"""
import re, random
import structured_gen as sg

# Blueprint tuple format:
# (bid, lang, domain, story_template, [(ability, q_template, a_template, cue_list), ...])
TRAIN_BLUEPRINTS = [
 # ---------------- Chinese 24 stories ----------------
 ('zh_port', 'zh', '港口集装箱调度与装卸冲突',
  "临港码头本周的调度日志显示：编号 BX-{n1} 的蓝色冷藏集装箱周一由理货员{p1}验收并暂存于 {city1} 堆场 A 区。周二凌晨{p2}接手夜班，把 BX-{n1} 吊运到 B 区接驳口，准备装上货轮“{org1}号”。但根据港口章程第 12 条：凡接入冷藏电源的集装箱若两小时之内未装船，必须移回 A 区并重新报检；只有未接电源的普通箱才不受此限制。码头电工在交接单上签字确认 BX-{n1} 从周二凌晨零时十分到两点三十分一直接着冷藏电源，而{p2}在个人备忘录里却写“{city2}方向货轮没靠岸，所以这箱货压根没接过冷电”。此外，值班室白板最上方贴着一张旧通知：“{org1}号”的配载主管是{p3}，任何人改动配载图须经{p3}签字。",
  [('time_change', 'BX-{n1} 从周一到周二在存放位置和保管责任人上经历了怎样的变化？', '周一在{city1}堆场A区、由{p1}验收保管；周二凌晨被{p2}吊运到B区接驳口，存放位置从A区变为B区，现场交接责任人从{p1}变为{p2}', [('B区', 1), ('A区', 1), ('周二', 3), ('周一', 3)]),
   ('conflict_detect', '关于 BX-{n1} 是否接入冷藏电源，材料中的两份说法是否矛盾？', '矛盾：码头电工签字交接单明确记录零时十分到两点三十分一直接冷藏电源，而{p2}备忘录声称“压根没接过冷电”，同一时段同一事实的肯定与否定不能同时成立', [('矛盾', 6), ('接冷藏电源', 1), ('没接过冷电', 6)]),
   ('merge_facts', '把港口章程第 12 条与电工交接单的事实合并，BX-{n1} 在两点三十分之后按规定应如何处理？是否需要重新报检？', '应移回 A 区并重新报检：它从 0:10 到 2:30 接着冷藏电源已超过两小时且当时未装船（按章程接入电源超两小时未装船须移回 A 区并重新报检）', [('必须', 4), ('章程', 4), ('移回', 2)]),
   ('long_range_ref', '最后配载规定里提到的“须经{p3}签字”中的 {p3} 是什么职务，最早是在材料的哪个位置指定的？', '{p3}是货轮“{org1}号”的配载主管，这一身份在材料最后值班室白板顶部贴的旧通知里指定（“{org1}号”的配载主管是{p3}）', [('配载主管', 0)]),
   ('uncertain_missing', '材料是否说明白 BX-{n1} 重新移回 A 区后，最终由哪一家内陆卡车公司运往外地？', '尚不能确定：材料只规定了码头内部移回 A 区和重新报检的流程，完全没有提及其后续内陆运输由哪家卡车公司承运', [('未', 4), ('不能确定', 4)])]),

 ('zh_hospital', 'zh', '医院夜班药品交接与过敏禁忌',
  "{p1}医生周一在{city1}中心医院开了处方：患者林某需使用药物 M-{n1}，每次剂量 {n2} 毫克。周三上午交接时，{p2}药师在系统里看到一条新备注：“患者周二皮试后对 M-{n1} 出现皮疹反应，已标记过敏。”但旧病历首页仍保留着{ p1 }周一打印的原始剂量单。医院安全规范写明：一旦过敏标记生效，应立即停用原药并改用替代方案 B；若患者仅有轻度胃肠道不适而未标记过敏，才允许减半原剂量继续观察。值班护士{p3}记录称“患者周二只是轻微胃胀，未见皮疹”。病历末尾又附了一条走廊谈话纪要：{p4}家属向护士询问能否把药片掰开分次服用，但病历未记录医生对掰药问题的答复。",
  [('conflict_detect', '{p2}看到的过敏标记与护士{p3}的描述在事实上有没有直接冲突？为什么？', '不直接构成同一命题的硬矛盾但存在重要分歧需核实：过敏标记记录的是“皮疹反应”，而{p3}写的是“轻微胃胀、未见皮疹”——胃胀与皮疹描述不同症状，可能是不同时间观察或漏记，不能凭两条文本直接断定谁在撒谎，需核对原始护理记录', [('皮疹', 1), ('胃胀', 1)]),
   ('merge_facts', '如果过敏标记确已生效，按医院安全规范应当执行什么处置？', '应立即停用原药 M-{n1} 并改用替代方案 B（安全规范明确：一旦过敏标记生效立即停用原药改用替代方案 B）', [('一旦', 4), ('立即', 2)]),
   ('time_change', '患者从周一到周三对该药物的处置状态发生了什么变化？', '周一是开具每次 {n2} 毫克的正常处方（尚未见过敏记录）；到周三交接时系统已出现皮试后过敏标记备注，按规范应进入停药评估状态', [('周一', 3), ('周三', 3), ('处方', 1)]),
   ('uncertain_missing', '能否根据病历确定家属提出的“把药片掰开分次服用”是否可行？', '尚不能确定：材料明确说病历未记录医生对掰药问题的答复，没有给出药物剂型或医嘱依据', [('未记录', 4), ('尚不能确定', 4)])]),

 ('zh_git', 'zh', '开源仓库合并冲突与分支权限',
  "开源项目 {org1} 的主分支 main 在周一的提交 {n1} 中由贡献者 {p1} 把默认缓存上限从 64MB 改成 128MB。周三，维护者 {p2} 在 issue 里留言建议“为了兼容嵌入式设备，还是把上限调回 64MB”，而贡献者 {p3} 当天直接提交了一个仅修改 README 文档的补丁，没有动任何配置代码。项目治理文档规定：修改核心配置文件必须获得两名维护者的 Approve 才能合入 main；仅修改文档目录下的文件则只需一名维护者 Approve。仓库权限页写明当前拥有维护者权限的账号只有两个：{p2} 和 {p4}（其中 {p1} 只是普通贡献者，没有维护者权限）。另外，分支 release-2 冻结规则写明：自周五零点起 release-2 禁止任何非热修复提交。",
  [('compose_multi', '当前对核心配置文件拥有合并审批权（维护者身份）的人具体是哪两位？{p1}是否在其中？', '{p2}和{p4}；{p1}不在其中（{p1}只是普通贡献者，没有维护者权限）', [('维护者', 5), ('权限', 0)]),
   ('merge_facts', '{p3}在周三提交的只改 README 的补丁要合入 main，最少需要几名维护者 Approve？', '只需一名维护者 Approve，因为它仅修改文档文件、没有修改核心配置文件（治理文档规定仅改文档目录文件只需一名维护者 Approve）', [('只需', 4), ('Approve', 4)]),
   ('conflict_detect', '{p1}提交的默认缓存改为 128MB 的代码事实，与 {p2}在 issue 里的建议是否构成代码状态的直接矛盾？', '不直接构成代码状态矛盾：{p1}的提交已经把 main 的代码改成 128MB，而{p2}只是在 issue 中提出“建议调回 64MB”的意向，建议本身并没有改变仓库代码', [('建议', 4), ('128MB', 1)]),
   ('long_range_ref', '材料开头所说的默认缓存修改（从 64MB 到 128MB）是谁在哪一天完成的？', '是贡献者{p1}在周一的提交 {n1} 中完成的', [('缓存', 1), ('周一', 3)]),
   ('uncertain_missing', '能否根据材料判断周五零点之后向 release-2 提交的一个内存泄漏紧急热修复补丁是否被允许？', '可以推断规则方向，但完整结果尚不能确定：规则允许“热修复”类提交豁免周五冻结，但材料没有给出该内存泄漏补丁是否已被项目方正式归类为热修复（以及是否满足热修复定义流程）的证据', [('热修复', 4), ('不能确定', 4)])]),

 ('zh_cold', 'zh', '冷链疫苗运输温度曲线',
  "{org1}物流公司负责把一批试剂从 {city1} 运往 {city2}。车载记录仪显示：周一上午 8:00 车厢温度为 4°C，之后每半小时升温 1°C；到上午 12:00 时温度已达到 12°C。公司在包装上贴的标准明确写着：这批试剂在 2°C 至 8°C 之间可安全存放；若连续处于 8°C 以上超过两小时，则必须报废，不得入库销售。质检员 {p1} 在 11:00 的手写记录里写“全程温度均在 8°C 以内”，而司机 {p2} 承认“11:30 之后我把制冷机关了一会，下车吃饭去了”。同一批货的单据末尾注明：本批货物的投保方是 {org2}，投保方联系人电话一栏被水渍晕开无法辨认。",
  [('conflict_detect', '{p1}在 11:00 写的“全程温度均在 8°C 以内”与车载记录仪的数据是否矛盾？', '矛盾：按每半小时升温 1°C 推算，从 8:00 的 4°C 到 10:00 已达 8°C，10:30 为 9°C、11:00 为 10°C，均高于 8°C，因此{p1}“全程均在 8°C 以内”的说法与记录仪曲线不符', [('矛盾', 6), ('温度', 1)]),
   ('merge_facts', '结合温度曲线与“连续超过 8°C 两小时必须报废”的标准，这批试剂到 12:00 是否满足报废条件？', '满足报废条件：温度从 10:00 之后持续高于 8°C（10:30 为 9°C，11:00 为 10°C，12:00 为 12°C），从 10:00 到 12:00 连续超 8°C 达到两小时，按标准必须报废、不得入库销售', [('必须', 4), ('连续', 4), ('导致', 2)]),
   ('time_change', '从周一 8:00 到 12:00，车厢温度的变化过程是怎样的？', '从 8:00 的 4°C 出发，每半小时升高 1°C，到 12:00 升到 12°C（净升高 8°C，全程单调上升）', [('温度', 1), ('8:00', 3), ('12:00', 3)]),
   ('uncertain_missing', '这批货物若报废，{org2}保险公司是否一定会全额赔付？', '尚不能确定：材料只说明{org2}是投保方，且联系人电话被水渍晕开，完全没有给出保险合同中的免责条款（例如人为关闭制冷机是否免责），无法判断赔付责任', [('尚不能确定', 4), ('保险', 1)])]),

 ('zh_sat', 'zh', '卫星地面站链路排障因果',
  "{org1}测控中心在 {city1} 站跟踪一颗低轨卫星。凌晨 2:15 值机员 {p1} 发现下行信号信噪比骤降。系统排障手册给出两条规则：规则甲，若天线伺服电机电流正常且高频头本振锁定指示灯熄灭，则判定为本振失锁故障；规则乙，本振失锁故障会直接导致下行载波无法正确解调、表现为信噪比读数骤降。值班日志确认：伺服电机电流 2.1A（正常范围），但高频头本振锁定指示灯在 2:14 至 2:40 之间一直熄灭。隔壁工位 {p2} 却坚持说“2:14 时我看到那盏灯是亮着的”。手册最后一页还写着：测控中心副主任 {p4} 拥有是否启动备用地面站的最终决定权。",
  [('merge_facts', '依据规则甲、规则乙与当前值班日志的观测事实，能够推出什么故障结论？', '可推出本振失锁故障（电流正常且锁定灯熄灭，满足规则甲全部条件），并进一步由规则乙推出“下行载波无法正确解调”这一因果后果', [('规则甲', 4), ('规则乙', 2), ('导致', 2)]),
   ('conflict_detect', '{p1}所在值班日志的“2:14 至 2:40 锁定灯一直熄灭”与 {p2}的说法是什么关系？', '事实陈述冲突（矛盾）：日志说 2:14 至 2:40 灯一直熄灭，{p2}明确说 2:14 看到灯亮着——同一时刻灯的状态不可能既熄灭又点亮', [('熄灭', 6), ('亮着', 6)]),
   ('time_change', '从 2:14 到 2:15，信号状态和锁定灯记录发生了什么先后关系？', '2:14 锁定指示灯进入熄灭状态（日志称此后至 2:40 一直熄灭），紧接着在 2:15 值机员{p1}观测到下行信噪比骤降', [('2:14', 3), ('2:15', 3)]),
   ('uncertain_missing', '测控中心是否已经决定启动备用地面站？由谁拍板？', '材料只说明了拍板权限归属（{p4}副主任拥有最终决定权），但没有记录{p4}本人是否已下达启动备用站的指令，因此是否启动尚不能确定', [('不能确定', 4), ('权限', 0)])]),

 ('zh_arch', 'zh', '考古探方地层与遗物年代',
  "在 {city1} 郊区的考古工地上，探方 T-{n1} 的发掘记录显示：第 1 层为近现代耕土，第 2 层出土了带有“{org1}”戳记的宋代青瓷残片。考古队员 {p1} 的日志写道：“第 2 层位于第 3 层之上，按地层叠压顺序，未被扰动时下层年代早于上层。”而在第 3 层中，队员 {p2} 发现了一枚清代铜钱。项目负责人 {p3} 在周报里解释：“如果第 3 层未遭盗洞或扰动破坏，里面不可能出现比第 2 层晚的清代铜钱；既然出现了清代铜钱，说明第 3 层存在后期扰动。”但隔壁探方 T-{n2} 的记录员却在白板上写了一句“T-{n1} 的第 2 层早于第 1 层中的民国地砖”。",
  [('merge_facts', '依据{p3}给出的条件规则，第 3 层出现了清代铜钱这一事实能推出什么结论？', '能推出第 3 层存在后期扰动（盗洞或扰动破坏）：因为规则给出“若未遭扰动则不可能出现比第2层晚的清代铜钱”，否定了后件“出现清代铜钱与未扰动不符”，按逆否推理可知未扰动假设不成立，即存在后期扰动', [('如果', 4), ('说明', 2), ('规则', 4)]),
   ('conflict_detect', '材料末尾白板上那句“T-{n1} 的第 2 层早于第 1 层中的民国地砖”与已知的地层叠压顺序是否一致？', '不一致（相互矛盾）：日志明确第 2 层叠压在第 3 层之上且整体顺序为第 1 层（近现代耕土）在上、第 2 层在下，未扰动时第 2 层年代早于第 1 层；但说“第 2 层早于第 1 层中的民国地砖”若指相对早晚，其实第 2 层（宋代）本来就早于民国地砖，真正与叠压位置冲突的是把“早晚年代”与“上下位置”混为一谈——按年代比较宋代青瓷确实早于民国地砖，该句本身在年代上不矛盾，但第 3 层出土清代铜钱才构成年代异常', [('早于', 3), ('民国', 1)]),
   ('time_change', '按年代从早到晚排列，宋代青瓷与民国地砖（及第3层铜钱所代表的清代）哪个更早？', '宋代青瓷最早（宋代），其次是清代铜钱（清代），民国地砖最晚（民国时期）', [('宋代', 3), ('清代', 3), ('民国', 3)]),
   ('uncertain_missing', '能否确定 T-{n1} 探方后期扰动的具体责任人姓名？', '尚不能确定：材料只证明存在后期扰动这一现象，没有任何关于扰动者身份或姓名的记录', [('尚不能确定', 4)])]),

 ('zh_fin', 'zh', '银行大额转账风控规则',
  "银行 {org1} 的风控手册规定：若单笔转账金额超过 {n1} 万元，且收款账户在过去 24 小时内有过异常登录，则自动触发人工复核，资金暂缓划出。客户 {p1} 在周二下午 3 点发起了一笔 {n2} 万元的转账（{n2} 大于 {n1}）。安全系统日志显示：收款账户在周二上午 9 点确实发生过一次异地异常登录。然而客服 {p2} 打电话向客户承诺：“这笔款今天 3 点半肯定已经到账了，系统不会拦。”柜面结算系统记录则显示该笔资金状态为“待复核挂起”，直到当晚 7 点仍未划出。风控中心负责人 {p3} 每季度轮岗一次，本周轮岗到分行信贷部。",
  [('merge_facts', '把风控规则与日志事实结合，{p1}这笔转账按系统规则应当处于什么处理状态？', '应触发人工复核并暂缓划出：单笔金额 {n2} 万元已超过 {n1} 万元阈值，且收款账户在 24 小时内（上午 9 点距下午 3 点约 6 小时）有异常登录记录，两个触发条件同时满足', [('且', 4), ('触发', 2), ('超过', 4)]),
   ('conflict_detect', '{p2}承诺的“3 点半肯定已到账”与柜面结算系统的实际记录是否矛盾？', '矛盾：客服声称 3:30 肯定到账，但结算系统记录显示资金一直为“待复核挂起”且到当晚 7 点仍未划出（款项未划出自然未到账），事实状态与承诺不符', [('矛盾', 6), ('挂起', 1)]),
   ('time_change', '从周二上午 9 点到晚上 7 点，围绕这笔交易发生了哪些时间节点事件？', '上午 9 点收款账户发生异地异常登录；下午 3 点{p1}发起转账；下午 3 点半客服声称已到账（实际未到账）；当晚 7 点资金仍处于待复核挂起未划出状态', [('9', 3), ('3', 3), ('7', 3)]),
   ('long_range_ref', '材料开头风控手册触发人工复核的两个“且”连接的前提条件分别是什么？', '两个条件分别是：(1) 单笔转账金额超过 {n1} 万元；(2) 收款账户在过去 24 小时内有过异常登录（两条件用“且”连接，须同时满足）', [('且', 4)])]),

 ('zh_editor', 'zh', '出版社书稿审校版本冲突',
  "出版社 {org1} 正在处理 {p1} 写的小说书稿。3 月 1 日送审的初稿中，主角的名字叫“沈青禾”；3 月 10 日作者发来的修订稿把主角改名成了“陆知远”，并要求后续所有章节统一用新名字。但排版员 {p2} 为了省事，直接把 3 月 1 日旧稿的第 1 到第 5 章合并进了 3 月 12 日的付印文件里，结果付印文件前 5 章仍写着“沈青禾”，第 6 章起才出现“陆知远”。责任编辑 {p3} 在审读意见里写：“本书主角在全书中应当自始至终保持同一个姓名。”而营销部的宣传海报上却印着“{p1}最新力作，主角沈青禾的传奇一生”。",
  [('conflict_detect', '{p3}的审读意见与 3 月 12 日付印文件的实际内容之间反映了什么矛盾？', '事实与规范要求冲突：{p3}要求主角全书自始至终保持同一个姓名，但付印文件前 5 章用“沈青禾”、第 6 章起用“陆知远”，前后姓名不统一，违反了全书一致的要求（同时说明付印文件混入了旧版修订稿）', [('矛盾', 6), ('一致', 4)]),
   ('time_change', '主角姓名从 3 月 1 日到 3 月 10 日发生了怎样的正式变更？', '3 月 1 日初稿主角名为“沈青禾”，3 月 10 日作者修订稿将主角正式改名为“陆知远”并要求后续统一使用新名', [('3 月 1 日', 3), ('3 月 10 日', 3), ('改名', 1)]),
   ('merge_facts', '造成付印文件前 5 章姓名与新名不一致的直接操作原因是什么？', '是排版员{p2}把 3 月 1 日旧稿的第 1 至第 5 章直接合并进了 3 月 12 日的付印文件（未采用 3 月 10 日修订后的新姓名），导致旧名与新名混排', [('导致', 2), ('合并', 0)]),
   ('long_range_ref', '最早被作者指定为主角正式新名字的是哪一个名字？', '“陆知远”（3 月 10 日修订稿把主角从“沈青禾”改名为“陆知远”）', [('陆知远', 1)])]),

 ('zh_chip', 'zh', '芯片流片批次追踪与参数筛选',
  "晶圆厂 {org1} 的流片批次记录显示：批次 L-{n1} 在周一完成光刻，其关键线宽测量值为 {n2} 纳米；周二蚀刻后同一批次的线宽复测值变为 {n3} 纳米。工艺工程师 {p1} 制定的验收规则是：复测线宽若低于 {n4} 纳米且漏电测试电流高于上限，该批次必须降级为工业级，不能按车规级出货；只有线宽与漏电两项都达标，才能盖车规合格章。测试部主管 {p2} 却在系统里给 L-{n1} 勾选了“车规合格”。质检员 {p3} 在备注里写“线宽虽然偏高，但漏电测试结果这一栏在导出时丢失，表里是空的”。",
  [('time_change', '批次 L-{n1} 的线宽测量值从周一到周二发生了什么变化？', '周一光刻后线宽为 {n2} 纳米，周二蚀刻后复测值变为 {n3} 纳米（数值发生了变化：{n3} 与 {n2} 之差为变化量）', [('周一', 3), ('周二', 3), ('线宽', 1)]),
   ('uncertain_missing', '仅根据现有记录，能否确认 L-{n1} 是否满足“漏电测试电流未超限”这一车规出货前提？', '尚不能确定：{p3}的备注明确指出漏电测试结果在导出时丢失、表格为空，缺少漏电电流是否超限的关键数据，不能臆测合格', [('丢失', 4), ('为空', 4), ('尚不能确定', 4)]),
   ('conflict_detect', '{p2}勾选的“车规合格”标签与工艺工程师 {p1} 制定的规则之间是否存在潜在违规风险？', '存在严重合规风险：规则要求线宽与漏电两项都达标才能盖车规合格章，而当前不仅漏电数据缺失，线宽数值 {n3} 纳米也不能脱离完整条件单独证明合格，{p2}直接勾选合格缺乏规则要求的完整证据', [('规则', 4), ('合格', 1)]),
   ('compose_multi', '这条产线上，“工艺工程师”“测试部主管”“质检员”分别对应材料中的哪三个人？', '工艺工程师是{p1}，测试部主管是{p2}，质检员是{p3}（三人是不同岗位角色）', [('工程师', 0), ('主管', 5), ('质检员', 0)])]),

 ('zh_lab', 'zh', '大学实验室试剂借用与责任链',
  "大学 {org1} 化学实验室规定：借用剧毒试剂必须同时持有导师签字单和实验室安全员发放单，两单齐全才能领出。研究生 {p1} 在周一找导师 {p2} 签了一张借用单，但安全员 {p3} 当天出差，没有开任何发放单。周四安全员回来后补开了发放单，并在系统里登记“已于周四将试剂交给 {p1}”。然而同宿舍的 {p4} 在周五的组会上说：“我周二就看见 {p1} 在通风橱里用那瓶试剂做实验了。”实验室门禁记录显示周一到周三 {p1} 确实刷卡进入过试剂室，但试剂室内部的单独领用柜钥匙一直由安全员保管。",
  [('merge_facts', '按实验室领用规定，周一{p1}凭单能合法领出剧毒试剂吗？为什么？', '不能合法领出：规定要求导师签字单和安全员发放单两单齐全才能领出，周一只有导师签字单，安全员{p3}出差未开发放单，缺少必备条件之一', [('必须', 4), ('齐全', 4), ('只有', 4)]),
   ('conflict_detect', '{p3}补开单的记录与 {p4}的说法是否构成表面矛盾？进一步结合钥匙保管规则能得出什么严谨结论？', '时间表面不一致但存在多种可能：{p3}系统记录说“周四”交给{p1}，{p4}说“周二就看见{p1}使用”。由于门禁证明周一到周三{p1}确实进过试剂室，但领用柜钥匙由安全员保管且{p3}周一出差，仅凭现有材料不能断定谁伪造记录（可能是归还/临时借用安全员在场或记录时间填错），直接冲突需要进一步核查领用柜开锁日志', [('矛盾', 6), ('周二', 3), ('周四', 3)]),
   ('time_change', '从周一到周四，{p1}手中两张领用单据的齐备状态如何变化？', '周一只有导师{p2}签字的借用单（缺安全员发放单，不齐备）；到周四安全员{p3}补开发放单后，两张单据才齐全', [('周一', 3), ('周四', 3), ('单据', 1)]),
   ('uncertain_missing', '能否百分百确定周二那天{p1}具体使用的那瓶试剂就是这批剧毒试剂？', '尚不能确定：材料只说{p4}看见{p1}“用那瓶试剂做实验”的口头转述，没有给出周二试剂瓶的标签编号或领用柜开柜日志作为物证', [('不能确定', 4)])]),

 ('zh_meteor', 'zh', '气象站仪器校准与观测偏差',
  "{org1}气象台在 {city1} 高山站安装了两支温度计。编号 A-{n1} 的主温度计自 1 月 1 日启用；编号 B-{n2} 的备用温度计从 1 月 10 日起投入使用。校准规程写明：当主、备两支温度计的读数差绝对值连续三次超过 1.5°C 时，应判定主温度计漂移并停用主表、改用备用表出报。1 月 12 日早 8 点三次对比读数分别为：主表 4.2/4.1/4.3°C，备用表 1.8/2.0/1.9°C。观测员 {p1} 在日志里写“差值不到 1°C，无需换表”，而值班长 {p2} 坚持“应该立即停用 A-{n1} 改由 B-{n2} 发报”。",
  [('merge_facts', '把校准规程与三次对比读数合并计算，是否满足停用主表的触发条件？', '满足：三次读数差绝对值分别为 |4.2−1.8|=2.4°C、|4.1−2.0|=2.1°C、|4.3−1.9|=2.4°C，连续三次均超过 1.5°C，因此应判定主温度计漂移并停用主表改用备用表', [('连续', 4), ('超过', 4), ('判定', 2)]),
   ('conflict_detect', '{p1}写的“差值不到 1°C”与实际读数是否矛盾？', '矛盾：三次差值约为 2.4°C、2.1°C、2.4°C，均明显超过 1.5°C 而不是“不到 1°C”，与两组真实读数相矛盾', [('矛盾', 6), ('1.5', 1)]),
   ('time_change', '从 1 月 1 日到 1 月 12 日，两台温度计的启用状态有何先后变化？', 'A-{n1} 主温度计 1 月 1 日启用；备用表 B-{n2} 1 月 10 日才投入使用；1 月 12 日经对比按规程主表漂移应停用，改由 B-{n2} 出报', [('1 月 1 日', 3), ('1 月 10 日', 3), ('1 月 12 日', 3)]),
   ('uncertain_missing', '两支温度计的采购价格和生产厂家型号是否可以从材料中获知？', '尚不能确定：材料只给了编号、启用日期和三次读数，完全没有提及价格或厂家型号', [('没有', 4), ('尚不能确定', 4)])]),

 ('zh_theater', 'zh', '剧院巡演档期与替身规则',
  "剧院 {org1} 的话剧《远山》巡演表安排：{p1} 出演第一场至第三场（5 月 1 日至 5 月 3 日）的男主角，{p2} 出演第四场至第六场（5 月 4 日至 5 月 6 日）。合同条款写明：若指定主演在演出前 12 小时内突发疾病，由 B 角{p3}顶替该场，且对外宣传海报须更换演员姓名；若只是普通迟到两小时以内，则不得启动 B 角替换。5 月 2 日下午，{p1} 因急性肠胃炎住院（医院证明开具时间为 5 月 2 日 14:00，当晚 19:30 有第二场演出）。经纪人 {p4} 却说：“我 5 月 1 日就跟剧院说过 {p1} 这几天嗓子一直沙哑，所以今天必须换 {p2} 上场。”",
  [('time_change', '按原巡演表，{p1}和{p2}原定各自负责哪几场、哪几天的演出？', '{p1}原定出演第一至第三场（5 月 1 日至 5 月 3 日）；{p2}原定出演第四至第六场（5 月 4 日至 5 月 6 日）', [('5 月 1 日', 3), ('5 月 4 日', 3), ('原定', 4)]),
   ('merge_facts', '根据医院证明与合同条款，5 月 2 日晚 19:30 的第二场应由谁上台？海报需如何处理？', '应由 B 角{p3}顶替第二场，并须更换对外宣传海报上的演员姓名：因为{p1}在演出前 12 小时内（14:00 距 19:30 为 5.5 小时）因急性肠胃炎住院，满足“指定主演突发疾病”条件（不是普通迟到），故触发 B 角规则', [('若', 4), ('须', 4), ('顶替', 2)]),
   ('conflict_detect', '{p4}说“嗓子沙哑，所以换 {p2} 上场”与合同条款规定的替换机制是否相符？', '不相符：合同规定的突发疾病顶替 B 角是{p3}，且替换条件是演出前 12 小时内突发疾病；{p2}是原定后几场主演而非合同指定的 B 角，{p4}要求换{p2}上场不符合合同替换条款', [('B 角', 4), ('不符', 6)]),
   ('uncertain_missing', '材料是否说明{p3}过去是否已经彩排过男主角的全部台词？', '尚不能确定：合同虽指定{p3}为 B 角，但材料没有提供其彩排次数或台词熟练程度的任何记录', [('没有提供', 4), ('尚不能确定', 4)])]),

 ('zh_water', 'zh', '自来水厂加氯消毒阈值',
  "水厂 {org1} 的净水工艺规程规定：出厂水游离余氯含量必须维持在 0.3 至 0.8 mg/L 之间；当检测值低于 0.3 mg/L 时，若原水浊度同时高于 5 NTU，则需先强化沉淀再补氯，不能直接大剂量猛加氯。周三早班化验员 {p1} 测得出厂水余氯为 0.21 mg/L，原水浊度为 7.2 NTU。副厂长 {p2} 在电话里指示：“别管沉淀池了，直接把氯投加泵开到最大，半小时内让余氯冲上去。”化验室主任 {p3} 在交接本上写：“按规程操作，先查沉淀。”",
  [('merge_facts', '依据化验值和工艺规程，{p1}测得的情况应触发哪一条处理路径？能否直接猛加氯？', '触发“低于 0.3 mg/L 且原水浊度高于 5 NTU”的强化沉淀路径：实测余氯 0.21 mg/L 低于 0.3，且原水浊度 7.2 NTU 高于 5，两条件同时满足，按规程需先强化沉淀再补氯，不能直接大剂量猛加氯', [('且', 4), ('不能', 4), ('先', 2)]),
   ('conflict_detect', '副厂长 {p2} 的电话指示与化验室主任 {p3} 的操作意见是否相互冲突？', '冲突：{p2}要求绕过沉淀池直接开到最大氯投加泵猛加氯，{p3}则要求按规程先强化沉淀再补氯，两种操作路径相反且前者违反既定规程', [('冲突', 6), ('直接', 4)]),
   ('uncertain_missing', '执行“先强化沉淀再补氯”后，出厂水余氯多久能恢复到 0.3 mg/L 以上？', '尚不能确定：规程只规定了处理顺序和阈值，没有给出沉淀池容量、水力停留时间或补氯后反应速率的具体参数，无法精确预测恢复时间', [('没有给出', 4), ('无法', 4)])]),

 ('zh_chess', 'zh', '围棋锦标赛积分与晋级规则',
  "围棋俱乐部 {org1} 春季积分赛规则规定：选手赢一盘得 3 分、平局得 1 分、输得 0 分；前四轮积分排名前八者进入决赛圈，若第 8 名与第 9 名积分相同，则比较直胜关系，直胜关系也相同再比对手分。前四轮结束后，{p1} 的战绩是 3 胜 1 负，{p2} 是 2 胜 2 平，{p3} 是 2 胜 1 平 1 负。其中 {p2} 在第 3 轮执黑战胜过 {p1}（{p1} 输给 {p2} 的那一盘正是第 3 轮对 {p2}）。赛事仲裁委员会主任是 {p4}，所有名次异议须在当晚 22:00 前由本人书面提出。",
  [('compose_multi', '先分别算出 {p1}、{p2}、{p3} 前三至四轮积分各是多少分？', '{p1}为 3×3+0=9 分（3胜1负）；{p2}为 2×3+2×1=8 分（2胜2平）；{p3}为 2×3+1×1+0=7 分（2胜1平1负）', [('积分', 1), ('得', 1)]),
   ('merge_facts', '如果{p1}排名第 8、另有另一名选手排名第 9 且与{p1}同分，能否直接按{p2}战胜{p1}的对局判定 p1 被淘汰？', '不能直接用{p2}与{p1}的那盘棋判 p1 被淘汰：规则中的“直胜关系”是用于打破第 8 名与第 9 名之间的同分，比较的是并列第 8、第 9 的两个人相互之间的胜负，而不是{p1}与未参与该同分排位的{p2}的历史对局', [('若', 4), ('则', 4), ('同分', 0)]),
   ('time_change', '第 3 轮的对局结果如何影响前四轮总积分？', '第 3 轮{p2}战胜{p1}使该轮{p2}得 3 分、{p1}得 0 分，这已计入前四轮总积分（{p1}的 1 负即来自第 3 轮对{p2}）', [('第 3 轮', 3), ('前四轮', 3)]),
   ('uncertain_missing', '材料能否告诉我们 {p1} 最终是否进入了前八名？', '尚不能确定：材料只给出了{p1}的积分（9分），没有给出其余全部参赛选手的总积分排名表，无法知道是否有超过 8 人积分高于 9 分（或并列情况）', [('没有给出', 4), ('尚不能确定', 4)])]),

 ('zh_farm', 'zh', '温室大棚授粉窗口与湿度',
  "农业基地 {org1} 的番茄大棚技术员 {p1} 记录：人工授粉规程要求环境温度在 15°C 至 28°C 之间且相对湿度低于 75% 时授粉成功率最高；若湿度高于 90%，花粉容易结团失效，必须开除湿风机至少两小时后再授粉。周三上午 9 点，大棚内温度 23°C、相对湿度 93%。种植主管 {p2} 却催促工人：“趁现在凉快，直接开始授粉，别等开除湿机了。”到上午 11 点，{p3} 复检湿度已降到 71%，但棚外下起暴雨导致大棚顶部通风口被临时关闭。",
  [('merge_facts', '按规程判断，周三上午 9 点和上午 11 点两个时刻分别是否适合直接人工授粉？', '上午 9 点（温度 23°C 但湿度 93%）：不适合，湿度高于 90% 会导致花粉结团失效，须开除湿风机至少两小时后再授粉；上午 11 点（湿度已降到 71%，低于 75%，温度虽当时未重测但按趋势通常仍在区间内——若需严格判定还缺 11 点温度实测值）：在 11 点温度仍处于 15–28°C 的前提下适合授粉', [('若', 4), ('必须', 4), ('低于', 1)]),
   ('conflict_detect', '{p2}“直接开始授粉”的催促与规程的湿度要求是否冲突？', '冲突：9 点实测相对湿度 93% 远高于规程最高成功率上限 75% 且触发“高于 90% 须除湿两小时”的限制条款，{p2}要求不等除湿直接授粉违反了规程条件', [('高于 90%', 4), ('冲突', 6)]),
   ('time_change', '上午 9 点到上午 11 点，大棚内哪一项指标发生了明确的数值变化？具体是多少？', '相对湿度发生了明确变化：从上午 9 点的 93% 降到上午 11 点的 71%（下降 22 个百分点），温度则只在 9 点给出了 23°C', [('湿度', 1), ('93%', 1), ('71%', 1)]),
   ('uncertain_missing', '要严格判定上午 11 点是否满足全部授粉温湿度条件，还缺少哪一项确切数据？', '缺少上午 11 点当时的实测温度数值（材料只给了 11 点湿度 71%，未给 11 点具体温度读数，无法确认是否处于 15–28°C）', [('缺少', 4), ('温度', 1)])]),

 ('zh_library', 'zh', '古籍修复借阅与页码追踪',
  "图书馆 {org1} 特藏部规定：明代刻本《{org2}集》每次只能由修复师在恒温修复室翻阅，且每人每次借阅不得超过 30 页。修复师 {p1} 周一借阅了第 1 至 25 页；周二他归还后由修复师 {p2} 借出第 26 至 50 页。周三清点时，馆长 {p3} 发现第 30 页夹缝里夹着一张写着“{p4} 借阅 3 月”的借书条，而《{org2}集》的原始捐赠登记册上写的捐赠人却是 {p1} 的祖父 {p4}。管理员起初以为是{p1}私自夹带私人物品，听了解释后又把登记册改成了“捐赠人：{p4}”。",
  [('compose_multi', '{p4}在这份材料里出现了哪两种身份，分别对应什么事实？', '{p4}一是原始捐赠登记册上登记的《{org2}集》原始捐赠人（也是{p1}的祖父），二是第 30 页夹缝里借书条上写的借阅读者姓名（写着“{p4} 借阅 3 月”）', [('捐赠人', 0), ('借书条', 0)]),
   ('time_change', '第 26 至 50 页这批书页的经手人在周一、周二有何交接变化？', '周一由{p1}借出第 1 至 25 页，周二归还后由{p2}借出第 26 至 50 页——所以第 26 至 50 页的经手人从周一开始空闲在馆内转为周二由{p2}借阅', [('周一', 3), ('周二', 3)]),
   ('conflict_detect', '管理员最初“{p1}私自夹带”的猜测与捐赠登记册的信息之间是什么逻辑关系？', '最初的猜测与登记册记载冲突（登记册写的是{p4}即{p1}祖父的名字，而非{p1}本人名字）；当管理员把猜测中的名字与{p1}混淆时造成了误认，更正后登记为{p4}与原始登记册恢复一致', [('捐赠人', 0), ('更正', 4)]),
   ('uncertain_missing', '第 30 页那张写“{p4} 借阅 3 月”的纸条具体是哪一年 3 月留下的？', '尚不能确定：纸条上只写了“3 月”，没有写具体年份，材料也没有给出其他断代信息', [('只写', 4), ('年份', 3), ('不能确定', 4)])]),

 ('zh_train', 'zh', '货运列车编组与调度区段',
  "货运调度中心 {org1} 规定：从 {city1} 发往 {city2} 的 K-{n1} 次列车，牵引机车在 {city3} 枢纽站必须更换一次司机乘务组，且编组站按规定不得超过 45 节车厢。调度表上 K-{n1} 次原定挂车 42 节，由司机 {p1} 从 {city1} 值乘至 {city3}，再由司机 {p2} 从 {city3} 接续值乘至终点 {city2}。中途临客加挂作业时，车站值班员 {p3} 临时加挂了 5 节平板车，而隔壁调度台的记录屏仍显示“总编组 42 节”。此外，站长 {p4} 出差在外，站内临时负责人是副站长 {p5}。",
  [('compose_multi', 'K-{n1} 次列车在两个区段（{city1}→{city3} 与 {city3}→{city2}）的司机分别是谁？在 {city3} 发生的工作变化叫什么？', '{city1}到{city3}区段司机是{p1}，{city3}到{city2}区段司机是{p2}；在枢纽站{city3}发生的是乘务司机组更换（更换一次值乘司机）', [('司机', 0), ('更换', 5)]),
   ('time_change', '加挂作业前后，列车的实际车厢总节数如何变化？是否触发超限？', '加挂前原定 42 节，临时加挂 5 节后实际编组变为 42+5=47 节，超过了规章规定的不得超过 45 节的上限（超出 2 节）', [('42', 3), ('47', 1), ('加挂', 2)]),
   ('conflict_detect', '隔壁调度屏显示的“总编组 42 节”与临时加挂 5 节后的实际情况是否矛盾？', '矛盾（屏幕信息过时/错误）：实际加挂后车厢数为 47 节，而屏幕仍显示加挂前的 42 节，两者对当前编组数量的描述不一致', [('42 节', 1), ('矛盾', 6)]),
   ('uncertain_missing', '发现超编后，副站长 {p5} 有没有权力批准这趟车带病超编发车？', '尚不能确定：材料只介绍了{p5}是站内临时负责人，没有给出站内规章中副站长的超编特批权限或是否必须拆减至 45 节以下的细则', [('尚不能确定', 4), ('权限', 4)])]),

 ('zh_diet', 'zh', '配餐中心过敏原标签核查',
  "中央厨房 {org1} 为小学配送营养午餐。菜单 A 的咖喱鸡肉里添加了花生酱作为增稠剂；菜单 B 的番茄牛腩不含任何坚果成分。配餐标准规定：凡是过敏原登记表上勾选“花生过敏”的学生，只能领取明确标注“无坚果”的套餐；严禁将含花生酱的菜品重新标注为无坚果。周二午餐时，配送员 {p1} 把贴有“无坚果”标签的箱子搬进了三年级教室，而三年级（2）班班主任 {p2} 签收单上写的套餐名称却是“花生咖喱鸡”。后勤主任 {p3} 事后核查发现，工人 {p4} 昨晚换箱贴时把两批箱子的外标签贴反了。",
  [('merge_facts', '根据“换箱贴把两批箱子外标签贴反”的事实和配餐标准，三年级教室收到的贴“无坚果”标签箱子里实际装的很可能是哪种菜？', '实际装的可能是含花生酱的咖喱鸡肉套餐：因为工人{p4}把两批箱子的外标签贴反了，导致实际含花生的菜品贴上了“无坚果”标签（如果该箱来自被对调的菜单 A 批次）——但注意：贴反标签说明了标签与内容错位的原因，仍需开箱核验才能 100% 确认该箱实物', [('贴反', 2), ('可能', 4)]),
   ('conflict_detect', '箱子外标签“无坚果”与班主任 {p2} 签收单上的“花生咖喱鸡”在信息上是否一致？', '不一致且互相矛盾：标签声称不含坚果，签收单却写明是含花生的“花生咖喱鸡”，两者对同一批次菜品属性的描述相反', [('无坚果', 1), ('花生', 6)]),
   ('time_change', '从昨晚贴标签到周二午餐配送，发生了什么导致标签失效的操作？', '昨晚工人{p4}换箱贴时把两批箱子的外标签贴反（导致标签与箱内菜品错位），周二配送员{p1}按错误外标签把箱子搬进了三年级教室', [('昨晚', 3), ('周二', 3)]),
   ('uncertain_missing', '三年级（2）班勾选“花生过敏”的学生当天是否实际吃到了花生？', '尚不能确定：材料说明了标签贴反和签收单矛盾，但没有记录这些学生是否最终被拦下未食用、或者实际食用了哪一箱食物，无法判定暴露结果', [('没有记录', 4), ('尚不能确定', 4)])]),

 ('zh_museum', 'zh', '博物馆借展展品温湿度条款',
  "博物馆 {org1} 与外地展馆签订借展合同，借出明代山水画《秋江图》。合同第 4 条约定：借展期间展厅照度不得超过 50 lux，相对湿度须保持在 45% 至 60% 之间；若接收方展厅连续三天相对湿度高于 65%，出借方有权单方终止借展并召回展品。第一周的周报显示：前四天展厅湿度分别为 48%、52%、55%、49%，第五天至第七天分别为 68%、70%、69%。借展方馆长 {p1} 在总结里说：“整周七天湿度全部在 60% 以下，完全符合合同。”出借方策展人 {p2} 拿着数据报表准备发函。",
  [('conflict_detect', '馆长 {p1} 声称的“整周七天湿度全部在 60% 以下”与周报数据是否矛盾？', '矛盾：周报明确记录第五天至第七天湿度分别为 68%、70%、69%，三天都高于 65%，显然不在 60% 以下，{p1}的说法与周报数据直接冲突', [('矛盾', 6), ('60%', 1)]),
   ('merge_facts', '根据合同第 4 条与第五至七天的数据，出借方 {org1} 获得什么合同权利？', '出借方获得单方终止借展并召回展品的权利：因为第五、六、七三天（连续三天）相对湿度分别为 68%、70%、69%，均高于 65% 阈值，完整满足合同约定的触发条件', [('若', 4), ('连续三天', 4), ('有权', 2)]),
   ('time_change', '第一周前四天与后三天的展厅相对湿度状态发生了怎样的阶段性变化？', '前四天（第1–4天）湿度分别为 48%、52%、55%、49%，全部在合同 45%–60% 区间内；从第五天起转为持续超标状态（68%、70%、69%，连续三天高于 65%）', [('前四天', 3), ('第五天', 3), ('湿度', 1)]),
   ('long_range_ref', '如果出借方策展人 {p2} 发函主张权利，他依据的是合同中哪一条的具体数字标准？', '依据合同第 4 条：展厅相对湿度须保持在 45% 至 60% 之间，以及“若连续三天相对湿度高于 65%，出借方有权单方终止借展并召回展品”（数字阈值 45%–60% 与 65%、连续三天）', [('第 4 条', 4), ('65%', 4)])]),

 ('zh_energy', 'zh', '水电站泄洪闸门调度条件',
  "水电站 {org1} 的防汛调度规程规定：当库水位超过汛限水位 {n1} 米，且气象部门发布流域未来 24 小时有特大暴雨红色预警时，应提前开启 3 号溢洪道预泄；若库水位超过 {n1} 米但无红色预警，则只开启 1 号小流量闸门调节。周三上午 10 点，水文站测得库水位为 {n2} 米（{n2} 高于 {n1}），省气象台同步发布了该流域的暴雨红色预警（有效期至周四上午 10 点）。值班主任 {p1} 签发了开启 3 号溢洪道的手令，而下游乡镇联络员 {p2} 报告“下游河道目前水位很低，完全可以直接开 3 号闸，不需要通知村民撤离”。预案总则最后一条写着：“凡开启 3 号溢洪道，必须提前两小时完成下游预警广播，否则禁止开启 3 号闸。”",
  [('merge_facts', '把防汛规程与预案总则最后一条合并，仅满足开 3 号溢洪道的水情和气象条件是否就能立刻开闸？', '不能立刻开闸：虽然库水位 {n2} 米超过 {n1} 米且已发布暴雨红色预警，满足了“应开启 3 号溢洪道预泄”的水情气象条件，但预案总则明确规定“凡开启 3 号溢洪道，必须提前两小时完成下游预警广播，否则禁止开启”，这是一个额外的必要条件，必须完成提前两小时广播才能开', [('必须', 4), ('否则', 4), ('且', 4)]),
   ('conflict_detect', '{p2}认为“下游水位低，不需要通知村民撤离（暗示无需预警）”与预案总则是否冲突？', '冲突：预案总则是无条件的强制前置程序——“凡开启 3 号溢洪道，必须提前两小时完成下游预警广播，否则禁止开启”，并未豁免低水位情况；{p2}以水位低为由取消预警程序违反了总则', [('冲突', 6), ('必须', 4)]),
   ('time_change', '库水位与红色预警的时间窗口是怎样的？', '周三上午 10 点库水位达到 {n2} 米；省气象台发布的暴雨红色预警从周三上午 10 点起生效、有效期至周四上午 10 点（持续 24 小时窗口）', [('周三', 3), ('周四', 3), ('24 小时', 3)]),
   ('uncertain_missing', '材料是否说明目前已经完成了“提前两小时下游预警广播”？', '尚不能确定：材料只写了值班主任{p1}签发了手令以及{p2}不建议通知村民，完全没有记录下游预警广播是否已经执行、何时完成', [('完全没有记录', 4), ('尚不能确定', 4)])]),

 ('zh_research', 'zh', '科研论文数据重复实验争议',
  "研究团队 {org1} 在论文初稿中报告：使用催化剂 C-{n1} 时，反应转化率达到了 {n1}%（材料内设定转化率数值见后）。实验员 {p1} 把原始实验表格中的重复 3 次结果（68%、72%、70%）取平均写成了“平均转化率 70%”。审稿人 {p2} 质疑：“表 2 中的样品 S-3 在附件照片里标注的日期是 2023 年 5 月，晚于论文实验部分声明的‘全部实验均在 2022 年内完成’。”通讯作者 {p3} 回复审稿意见称：“S-3 只是补做的重复验证实验，不影响主体实验均在 2022 年完成这一陈述，但表格里确实把 2023 年的补做数据混进了 2022 年批次均值。”",
  [('time_change', 'S-3 样品的实验日期与论文声明的主体实验完成时间窗之间存在怎样的时间关系？', '主体实验声明在 2022 年内完成，而 S-3 附件照片标注日期为 2023 年 5 月，比声明的时间窗口晚了一年多，不在 2022 年的时间窗内', [('2022', 3), ('2023', 3), ('2023 年 5 月', 3)]),
   ('conflict_detect', '{p3}的回复内部，“不影响主体实验均在 2022 年完成”与“把 2023 年数据混进了 2022 年批次均值”两句放在一起是否自洽？', '表面解释与数据污染事实存在张力但不完全等同矛盾：主体实验完成时间陈述本身可能为真，但若表格把 2023 年补做数据混入 2022 年批次均值并标注为 2022 年批次结果，则“该表均值完全来自 2022 年实验”的表述就不成立，两者在“该表是否纯粹反映 2022 年批次”上构成事实不一致', [('2023', 3), ('矛盾', 6), ('混入', 4)]),
   ('merge_facts', '按 {p1} 给出的三次重复实验数值 68%、72%、70%，算术平均值是多少？', '平均值为 (68% + 72% + 70%) ÷ 3 = 210% ÷ 3 = 70%，{p1}的算术计算本身正确', [('平均', 1)]),
   ('uncertain_missing', '审稿人能否仅凭现有信息断定论文存在故意数据造假的主观动机？', '尚不能确定：材料只能确认时间标注冲突与跨年度数据混入表格的事实，无法直接区分是无意整理失误、标注笔误还是主观故意造假，缺少主观意图证据', [('尚不能确定', 4), ('证据', 4)])]),

 ('zh_rent', 'zh', '房屋租赁押金与维修责任',
  "租客 {p1} 与房东 {p2} 于 3 月 1 日签订位于 {city1} 的住房租赁合同，租期一年，月租金 {n1} 元，押金 {n2} 元。合同第 7 条约定：自然老化导致的电器损坏由房东负责维修，租客人为损坏则由租客赔偿；退租时若无未结清水电费且房屋无超出正常损耗的人为破坏，房东须在 7 日内全额退还押金。租期第六个月（9 月 12 日）空调压缩机突然烧坏，维修师傅 {p3} 出具检测单写明“压缩机内部线圈老化烧毁，非外部撞击或私拆痕迹”。2024 年 3 月退租时，{p2} 却以“空调曾坏过”为由要扣掉全部押金。",
  [('compose_multi', '合同中的出租方和承租方分别是谁？维修师傅 {p3} 扮演什么角色？', '出租方（房东）是{p2}，承租方（租客）是{p1}；维修师傅{p3}是第三方出具故障原因检测单的专业人员（证明损坏属于自然老化）', [('出租', 0), ('承租', 5), ('检测单', 0)]),
   ('merge_facts', '结合合同第 7 条与 {p3} 的检测单，9 月 12 日空调维修费用按约定应由谁承担？', '应由房东{p2}承担：检测单明确为“压缩机内部线圈老化烧毁，非外部撞击或私拆痕迹”，属于合同约定的“自然老化导致的电器损坏”，按第 7 条由房东负责维修', [('若', 4), ('则', 4), ('老化', 1)]),
   ('time_change', '从 3 月 1 日签约到次年 3 月退租，租期约定了多久？中间哪个月发生了空调故障？', '合同约定租期为一年（3 月 1 日起一年，至次年 3 月退租）；在租期第六个月即 9 月 12 日发生了空调压缩机烧坏事件', [('一年', 3), ('9 月 12 日', 3), ('第六个月', 3)]),
   ('uncertain_missing', '要判断退租时房东最终最多能合法扣除多少押金，还缺少哪一类关键事实？', '缺少退租交接时的水电费结清账单以及房屋是否存在超出正常损耗的人为破坏的验收记录（合同退还条件是“无未结清水电费且无超正常损耗人为破坏”，材料未给出退租验房与水电结算结果）', [('缺少', 4), ('尚不能确定', 4)])]),

 ('zh_music', 'zh', '录音棚母带版本与授权期限',
  "音乐厂牌 {org1} 与歌手 {p1} 签约录制单曲《夜航》。版权授权书记载：词曲著作权属于词曲作者 {p2}，录音母带版权归厂牌 {org1} 所有，授权商用期限为 2021 年 1 月 1 日至 2025 年 12 月 31 日。混音师 {p3} 在 2023 年 6 月交付了最终母带 V3；而歌手 {p1} 在 2026 年 2 月的一场商业演唱会擅自播放了母带 V3 作为伴奏，声称“我自己参与演唱的歌我随便用”。制作人 {p4} 指出：原词曲作者 {p2} 早在 2025 年 12 月就发函表示到期后不再续签商业录音授权。",
  [('time_change', '授权商用期限的起止时间是什么？2026 年 2 月与最终母带 V3 交付时间相隔多久？', '授权商用期限为 2021 年 1 月 1 日至 2025 年 12 月 31 日；最终母带 V3 于 2023 年 6 月交付，到 2026 年 2 月已交付约两年零八个月', [('2021', 3), ('2025', 3), ('2023', 3), ('2026', 3)]),
   ('compose_multi', '词曲著作权、录音母带版权归分别属于谁？歌手 {p1} 拥有词曲著作权或母带版权吗（按材料）？', '词曲著作权属于词曲作者{p2}，录音母带版权归厂牌{org1}所有；按材料，歌手{p1}既不是词曲著作权人也不是录音母带版权人（他只是参与演唱者）', [('著作权', 5), ('母带', 0)]),
   ('merge_facts', '综合授权到期日、词曲作者不续签函和 {p1} 的演唱者身份，2026 年 2 月商业演唱会播放母带 V3 是否有授权依据？', '没有授权依据：商业录音授权已于 2025 年 12 月 31 日到期，词曲作者{p2}明确不续签，且{p1}本身并非母带或词曲权利人，“自己演唱过”不等于拥有商业播放授权，2026 年 2 月的商用播放超出原授权期且缺乏续签许可', [('到期', 3), ('缺乏', 4), ('依据', 4)]),
   ('conflict_detect', '{p1}声称“我自己参与演唱的歌我随便用”与授权书规定的权利归属是否冲突？', '冲突：授权书明确规定词曲著作权归{p2}、录音母带版权归{org1}，{p1}只是演唱者且授权期已届满，{p1}认为演唱者身份可以不受限制随意使用的说法与权利归属条款相矛盾', [('冲突', 6), ('著作权', 5)])]),

 # ---------------- English 24 stories ----------------
 ('en_airport', 'en', 'Airport runway maintenance and NOTAM notices',
  "At {org1} Airport in {city1}, runway 2-7L was closed for resurfacing from Monday 22:00 until Wednesday 06:00. Operations officer {p1} logged that on Tuesday at 14:00 an inspection car drove along 2-7L to test the new asphalt. Pilot {p2} radioed air traffic control asking to land on 2-7L on Tuesday at 15:30 because runway 0-9L was congested. Airport regulation R-4 states: if a runway is closed by an active NOTAM notice and its surface temperature exceeds 55°C, no aircraft may land on it, regardless of surface dryness; a closed runway may only reopen after an official NOTAM cancellation signed by the duty manager {p3}. A whiteboard near the control tower still listed the old manager name {p4}, who retired last month.",
  [('time_change', 'When was runway 2-7L closed, and during that closure what activity happened at Tuesday 14:00?', 'Runway 2-7L was closed from Monday 22:00 to Wednesday 06:00; inside that window, on Tuesday at 14:00 operations officer {p1} logged an inspection car driving along it to test the new asphalt', [('Monday', 3), ('Tuesday', 3), ('closed', 1)]),
   ('merge_facts', 'Under rule R-4, what two conditions together forbid aircraft landing on 2-7L, and can ATC waive them just because a pilot asks?', 'Landing is forbidden if (1) an active NOTAM closure is in effect and (2) surface temperature exceeds 55°C (rule uses "if ... and ..."), and reopening requires an official NOTAM cancellation signed by duty manager {p3}; a pilot request alone cannot override R-4', [('if', 4), ('and', 4), ('signed', 4)]),
   ('uncertain_missing', 'Does the text state whether the surface temperature of 2-7L at Tuesday 15:30 actually exceeded 55°C?', 'Cannot be determined: the text gives the closure window and rule R-4 but never provides a measured surface temperature value at 15:30, so the temperature condition is unknown', [('never provides', 4), ('Cannot be determined', 4)]),
   ('conflict_detect', 'Is there a conflict between the duty-manager authority stated in the current rule and the name on the whiteboard near the tower?', 'Yes, a stale-record mismatch: current rule assigns NOTAM cancellation signature authority to duty manager {p3}, whereas the tower whiteboard still displays {p4}, who retired last month and is no longer the current duty manager', [('conflict', 6), ('retired', 1)])]),

 ('en_farm_coop', 'en', 'Dairy cooperative cold-chain batch tracing',
  "Cooperative {org1} collects raw milk from farms around {city1} and {city2}. Tanker {p1} loaded milk from Farm A on Monday morning at 4°C and drove to the central dairy, arriving at 10:30 with a recorded tank temperature of 7.5°C. Quality rule Q-2 states: raw milk must be kept below 8°C during transport, and any tank that exceeds 8°C for more than 45 continuous minutes must be rejected at intake. Driver {p1} later admitted that between 09:40 and 10:40 the refrigeration unit was switched off while he repaired a trailer light, and the intake probe at 11:00 read 10.2°C. Supervisor {p2} nevertheless entered 'Accepted — all temperatures compliant' in the receiving ledger. The receiving bay is supervised by foreman {p3}.",
  [('time_change', 'How did the milk tank temperature change across Monday morning according to the readings?', 'It started at 4°C during loading on Monday morning, reached 7.5°C at 10:30 arrival, and rose further to 10.2°C by the 11:00 intake probe reading after refrigeration was switched off from 09:40 to 10:40', [('4°C', 1), ('7.5°C', 1), ('10.2°C', 1), ('09:40', 3)]),
   ('merge_facts', 'Combine rule Q-2 with the driver\'s admission and probe readings: does the batch meet mandatory rejection criteria?', 'Yes, mandatory rejection applies: refrigeration was off for a full hour from 09:40 to 10:40 and temperature reached 10.2°C (above 8°C), indicating continuous temperature above 8°C exceeding 45 minutes (at minimum once past 10:00 until after 10:45 before cooling resumes), so the tank must be rejected at intake', [('exceeds', 4), ('must', 4), ('rejected', 2)]),
   ('conflict_detect', 'Does supervisor {p2}\'s ledger entry conflict with the temperature evidence?', 'Yes: {p2} wrote "Accepted — all temperatures compliant", whereas measured temperatures reached 7.5°C approaching the limit and 10.2°C (over the 8°C limit) and the refrigeration outage exceeded the allowed duration, so temperatures were not all compliant', [('compliant', 1), ('conflict', 6), ('10.2', 1)]),
   ('long_range_ref', 'Who has supervisory responsibility for the receiving bay mentioned near the end of the report, and who drove the tanker at the start?', 'The receiving bay is supervised by foreman {p3} (stated at the end), while the tanker was driven by {p1} (stated at the beginning)', [('foreman', 5), ('receiving bay', 0)])]),

 ('en_network', 'en', 'Data-center router failover and maintenance windows',
  "Network operator {org1} maintains two core routers, R1 and R2, in its {city1} facility. Architecture note N-1 says: normal traffic is carried by R1; if R1 loses both uplink interfaces simultaneously, automatic failover shifts all traffic to R2 within 5 seconds; if only one uplink fails while BGP sessions on the other remain established, traffic stays on R1. On Thursday at 03:12, monitoring showed R1 lost uplink U1, while uplink U2 stayed up with all BGP sessions established. Engineer {p1} paged the team saying 'both uplinks went down at once, failover already happened', whereas on-call engineer {p2} replied 'R2 interface counters are flat, zero new flows arrived'. The maintenance budget for Q3 is controlled by finance lead {p4}.",
  [('merge_facts', 'Applying architecture note N-1 to the monitoring facts at 03:12, should automatic failover to R2 have occurred?', 'No, automatic failover should not have triggered: rule N-1 triggers failover only if BOTH uplink interfaces fail simultaneously, but at 03:12 U1 failed while U2 stayed up with established BGP sessions (the branch explicitly stating traffic stays on R1 applies)', [('both', 4), ('stays on R1', 4), ('triggers', 2)]),
   ('conflict_detect', 'Do engineer {p1}\'s statement and on-call engineer {p2}\'s observation conflict with each other?', 'Yes, they conflict: {p1} claimed both uplinks went down and failover already happened, whereas {p2} observed R2 counters flat with zero new flows, which matches monitoring showing U2 still up and contradicts {p1}\'s claim', [('conflict', 6), ('zero new flows', 6)]),
   ('time_change', 'At 03:12, how did uplink U1 and uplink U2 states differ?', 'At 03:12, uplink U1 failed (went down) while uplink U2 remained up with all BGP sessions established — their states diverged rather than failing together', [('03:12', 3), ('U1', 1), ('U2', 1)]),
   ('uncertain_missing', 'How much money was actually allocated to the Q3 maintenance budget?', 'Cannot be determined: the text only names finance lead {p4} as the controller of the Q3 budget, without stating any dollar figure or allocation amount', [('Cannot be determined', 4), ('budget', 1)])]),

 ('en_hotel', 'en', 'Hotel overbooking and loyalty tier rules',
  "Grand Harbor Hotel ({org1}) in {city1} had 120 rooms booked for Saturday night, but its physical inventory is 115 rooms. Loyalty policy L-5 states: when overbooking forces relocation of guests, priority for staying in-house goes to Diamond-tier members first, then Gold-tier, while non-members are relocated first; relocated guests receive a paid room at partner hotel {org2} plus 300 loyalty points. Guest {p1} is a Diamond member, guest {p2} is Gold, and guest {p3} has no membership. Front-desk clerk {p4} told {p3} 'you will get 1,000 points because you checked in earliest', even though the loyalty policy booklet at the desk states 300 points.",
  [('compose_multi', 'If five non-members, two Gold members and one Diamond member must be relocated due to overbooking (and higher tiers stay first), which groups are moved first and what compensation does each relocated guest get?', 'Non-members ({p3}\'s group) are relocated first, then Gold-tier guests ({p2}\'s group) if more relocations are still needed, while Diamond-tier members ({p1}\'s group) have highest priority to stay in-house; each relocated guest receives a paid room at partner hotel {org2} plus 300 loyalty points', [('priority', 5), ('300 loyalty points', 1)]),
   ('conflict_detect', 'Does clerk {p4}\'s promise of 1,000 points match the policy booklet?', 'No, it conflicts with policy: the policy booklet specifies 300 loyalty points for relocated guests, while clerk {p4} promised 1,000 points on the grounds of checking in earliest (check-in time priority is not in the rule)', [('conflict', 6), ('300', 1), ('1,000', 6)]),
   ('uncertain_missing', 'Will guest {p1} definitely be relocated on Saturday night?', 'Cannot be determined from these facts alone: although there are 5 more bookings than physical rooms (120 vs 115), {p1} is a Diamond member with highest priority to stay in-house; whether {p1} keeps a room depends on how many Diamond-tier guests are among those 120 bookings, which the text does not give', [('Cannot be determined', 4), ('Diamond', 5)])]),

 ('en_biotech', 'en', 'Biotech assay plate contamination rules',
  "Biotech firm {org1} ran assay plates P-{n1} and P-{n2} on Tuesday. Standard operating procedure S-9 says: if a negative control well shows fluorescence above threshold T={n3}, the entire plate is invalid and must be repeated with fresh reagents; a high positive control does not by itself invalidate a plate. Technician {p1} recorded negative control = {n4} (above T) and positive control within range for plate P-{n1}. For plate P-{n2}, negative control was below T, but positive control exceeded its upper limit. Scientist {p2} annotated the report 'both plates valid because positive signals were strong'. Lab director {p3} signs all repeat-test authorizations.",
  [('compose_multi', 'Which technician recorded the control values mentioned above, and who signs repeat-test authorizations?', 'Technician {p1} recorded the control values, and Lab director {p3} signs all repeat-test authorizations', [('Technician', 0), ('signs', 5)]),
   ('merge_facts', 'According to SOP S-9, should plate P-{n1} be invalidated and repeated?', 'Yes: S-9 invalidates a plate whenever a negative control well exceeds threshold T={n3}; technician {p1} recorded negative control = {n4} which is above T, so the entire plate is invalid and must be repeated with fresh reagents regardless of the positive control being in range', [('whenever', 4), ('if', 4), ('must', 2)]),
   ('conflict_detect', 'Does scientist {p2}\'s reason "both plates valid because positive signals were strong" agree with S-9?', 'No, it contradicts S-9: S-9 explicitly states that a high positive control does not by itself invalidate a plate and that negative control above threshold invalidates the plate; strong positive signals cannot rescue a plate whose negative control failed, so {p2}\'s stated reasoning contradicts S-9', [('contradict', 6), ('negative control', 1)]),
   ('uncertain_missing', 'Must plate P-{n2} be invalidated by the negative-control rule?', 'No, not by that rule: for P-{n2} the negative control was below threshold T (and a high positive control alone does not invalidate a plate under S-9), so the S-9 negative-control invalidation condition is not met (other unspecified QC rules are not stated)', [('below threshold', 1), ('not invalidate', 4)])]),

 ('en_retro', 'en', 'Museum restoration solvent compatibility',
  "Conservator {p1} at museum {org1} restored a canvas dated 1874 in studio room R-{n1}. Material safety sheet S-4 warns: solvent X dissolves dammar varnish within 30 seconds of contact, whereas solvent Y leaves dammar varnish intact; never mix solvent X with solvent Y in an open tray because heat is released. On Monday {p1} used solvent Y to clean a test patch without damage. On Tuesday assistant {p2} accidentally poured solvent X into the tray that still held solvent Y residue, and both noticed mild warming of the liquid. Director {p3} asked whether the painting's surface could be cleaned with solvent X to 'work faster'.",
  [('time_change', 'Compare Monday and Tuesday solvent handling events in the restoration studio.', 'On Monday conservator {p1} used solvent Y on a test patch and left dammar varnish undamaged; on Tuesday assistant {p2} poured solvent X into a tray containing solvent Y residue, causing mixing and mild warming', [('Monday', 3), ('Tuesday', 3)]),
   ('merge_facts', 'Combining safety sheet S-4 with the Tuesday mixing observation, is the observed warming consistent with S-4, and is using solvent X on a dammar-varnished painting surface advisable?', 'The mild warming is fully consistent with S-4 (mixing X and Y releases heat, and the observed mild warming matches that rule), and using solvent X directly on a dammar-varnished painting surface is NOT advisable because S-4 states solvent X dissolves dammar varnish within 30 seconds of contact', [('because', 2), ('within', 4), ('NOT advisable', 4)]),
   ('uncertain_missing', 'Can we confirm how much heat or what exact temperature rise occurred in the tray on Tuesday?', 'Cannot be determined: the text reports only qualitative "mild warming of the liquid" without any thermometer reading or temperature measurement', [('Cannot be determined', 4), ('qualitative', 1)])]),

 ('en_legal', 'en', 'Contract offer, counteroffer, and acceptance timing',
  "Supplier {org1} sent buyer {p1} a written quotation on March 1 offering 500 units at ${n1} each, valid until March 10. On March 5, buyer {p1} emailed back proposing to buy 500 units at ${n2} each (lower than ${n1}). Sales manager {p2} of {org1} replied on March 7: 'We keep our original price ${n1}; payment terms net-30.' On March 9, {p1} signed and returned a document accepting the March 1 price of ${n1} with net-30 payment terms, and supplier {p3} countersigned on March 10 at 11:00 (within the validity window ending March 10). Company seal custody belongs to legal officer {p4}.",
  [('time_change', 'List the chronological sequence of commercial offers and counteroffers from March 1 to March 10.', 'March 1: {org1} offered 500 units at ${n1}; March 5: buyer {p1} counter-proposed ${n2} (lower price, a counteroffer); March 7: sales manager {p2} maintained ${n1} with net-30 terms; March 9–10: {p1} accepted ${n1} net-30 on March 9 and {p3} countersigned on March 10 at 11:00, inside the March 10 validity deadline', [('March 1', 3), ('March 5', 3), ('March 7', 3), ('March 10', 3)]),
   ('merge_facts', 'What is the legal/contractual effect under ordinary offer-and-counteroffer principles of {p1}\'s March 5 email proposing ${n2}?', 'Under standard contract-formation principles, proposing a different price (${n2}) on March 5 operates as a counteroffer and rejects the original March 1 offer terms as stated, which is why {org1} had to re-state its original ${n1} price with net-30 terms on March 7', [('because', 2), ('proposing', 4)]),
   ('uncertain_missing', 'Is there any jurisdiction-specific statute or arbitration clause governing disputes under this deal?', 'Cannot be determined from the text: no governing law jurisdiction, venue or dispute-resolution clause is mentioned anywhere in the passage', [('no', 4), ('Cannot be determined', 4)])]),

 ('en_rail', 'en', 'Railway signal block occupancy and fallback',
  "Rail corridor {org1} between {city1} and {city2} uses track-circuit blocks. Rule SIG-2 states: if two consecutive block track-circuits report 'occupied' while a train is scheduled to enter only one of them, the interlocking must hold the home signal at red; dispatchers may not manually clear the home signal unless a physical track walk by a licensed inspector confirms both blocks are clear. At 11:20 on Friday, blocks B7 and B8 both showed 'occupied', although only one train (driver {p1}) was due. Dispatcher {p2} cleared the signal anyway by overriding interlock, claiming 'both circuits always false-trigger in rain'. Inspector {p3} arrived at 11:35 and found maintenance crew {p4} working with a heavy rail trolley on block B8.",
  [('compose_multi', 'Who is the train driver, who overrode the signal, and which two entities were physically present on or linked to the track?', 'Train driver is {p1}; dispatcher {p2} overrode and cleared the signal; inspector {p3} performed the physical track walk at 11:35 and maintenance crew {p4} was physically present with a heavy rail trolley on block B8', [('driver', 0), ('dispatcher', 5), ('inspector', 0)]),
   ('merge_facts', 'Why does the discovery by inspector {p3} at 11:35 show that rule SIG-2\'s safety concern was justified?', 'Because the second block B8 was genuinely occupied by a physical obstacle — maintenance crew {p4} with a heavy rail trolley — so B8 was NOT actually clear; dispatcher {p2}\'s assumption that both block circuits were false-triggering was factually wrong, and SIG-2 explicitly forbids manual clearing without a confirming physical walk', [('genuinely', 1), ('forbids', 4), ('because', 2)]),
   ('time_change', 'What happened at 11:20 versus 11:35 on Friday?', 'At 11:20 both B7 and B8 reported occupied and dispatcher {p2} cleared the signal by override; at 11:35 inspector {p3} arrived and conducted the physical check that found maintenance crew {p4} and their trolley on block B8', [('11:20', 3), ('11:35', 3)])]),

 ('en_energy_grid', 'en', 'Battery storage dispatch and grid frequency rules',
  "Grid operator {org1} operates a battery station outside {city1}. Dispatch rule D-7 states: when grid frequency falls below 49.8 Hz, the battery must discharge at full rated power within 2 seconds; when frequency exceeds 50.2 Hz, the battery switches to charging mode; inside the normal band [49.8, 50.2] Hz it holds standby. At 14:05 on Sunday the frequency dropped to 49.62 Hz and stayed there for 20 seconds. Operator {p1} logged 'battery discharged at full power from 14:05:02', while telemetry screen next to {p2} showed active power output = 0 MW from 14:05 to 14:05:15. Station chief {p3} inspects logs every Monday at 09:00.",
  [('merge_facts', 'According to rule D-7 and the measured grid frequency of 49.62 Hz, what action was required from the battery at 14:05?', 'Full-power discharge within 2 seconds: 49.62 Hz is below the 49.8 Hz lower threshold, which mandates the battery discharge at full rated power within 2 seconds (it is neither in charging mode nor in standby band)', [('below', 4), ('must', 4), ('discharge', 2)]),
   ('conflict_detect', 'Does {p1}\'s log claim agree with the telemetry screen observed by {p2}?', 'No, they directly conflict: {p1} logged full-power discharge starting at 14:05:02, whereas telemetry showed active power output = 0 MW continuously from 14:05 to 14:05:15 (which covers 14:05:02 through 14:05:15), so power was not being discharged at full rated output', [('conflict', 6), ('0 MW', 1)]),
   ('uncertain_missing', 'Why did telemetry show 0 MW despite the low frequency (hardware fault, software disable, or manual override)?', 'Cannot be determined: the text states what happened (0 MW output) and gives conflicting log claims, but provides no diagnostic fault code, software flag or operator override record identifying the root cause', [('Cannot be determined', 4), ('root cause', 4)])]),

 ('en_chem_lab', 'en', 'University chemical storage incompatibility',
  "University storeroom {org1} follows safety chart C-3: strong acids and cyanide salts must never be stored in the same unsegregated cabinet because acid contact releases toxic hydrogen cyanide gas; oxidizers must likewise be separated from organic solvents. Chemistry professor {p1} ordered two cabinets: cabinet C-A for acids and cabinet C-B for cyanide salts. On Wednesday cleaner {p2} placed a bottle of hydrochloric acid into cabinet C-B beside sodium cyanide bottles 'to save space'. Graduate student {p3} noticed and moved the acid back to cabinet C-A four hours later, reporting no odor. Safety officer {p4} reviews storeroom CCTV weekly on Fridays.",
  [('conflict_detect', 'Was cleaner {p2}\'s action compatible with safety chart C-3, and why?', 'No, it directly violated C-3: placing hydrochloric acid (a strong acid) in the same unsegregated cabinet as sodium cyanide (a cyanide salt) violates the explicit rule forbidding storing acids and cyanide salts together because acid contact can release toxic HCN gas', [('violated', 4), ('never', 4), ('because', 2)]),
   ('time_change', 'How long was the acid kept in cabinet C-B, and when was the hazard removed?', 'Cleaner {p2} placed the acid in cabinet C-B on Wednesday and graduate student {p3} moved it back to cabinet C-A four hours later — so the improper co-storage lasted about four hours before the hazard was removed', [('Wednesday', 3), ('four hours', 3)]),
   ('uncertain_missing', 'Does "reported no odor" prove conclusively that zero hydrogen cyanide gas was released?', 'No, it cannot conclusively prove zero release: odor perception is not a quantitative gas measurement and some individuals cannot reliably smell cyanide at low concentrations; the text gives no gas-sensor readings, only the absence of reported odor (human sensory report)', [('Cannot', 4), ('no gas-sensor readings', 4)])]),

 ('en_court', 'en', 'Court witness alibi timeline cross-check',
  "In case file F-{n1}, defendant {p1} told investigators on Monday that he spent all of March 14 evening at the {city1} public library from 18:00 to 21:00. Librarian {p2} confirmed {p1}'s library card was used to enter the turnstile at 18:12. However, a taxi receipt in {p1}'s coat pocket shows a paid ride starting in {city1} at 19:05 and dropping off at the harbor pier at 19:32. Detectives also found a second receipt for a ride back to the library at 20:40. Library policy states cards can also be swiped by a family member borrowing on someone's behalf. Detective {p3} leads the interview on Wednesday.",
  [('time_change', 'Trace the known timestamps in the timeline of March 14 evening.', 'Library turnstile entry using {p1}\'s card at 18:12 (consistent with his alibi start of 18:00); taxi ride departing {city1} at 19:05 and reaching harbor pier at 19:32; return taxi ride heading back to the library at 20:40; defendant claimed continuous presence until 21:00', [('18:12', 3), ('19:05', 3), ('19:32', 3), ('20:40', 3)]),
   ('conflict_detect', 'Does the taxi ride from {city1} to the harbor pier at 19:05–19:32 conflict with the defendant\'s statement, and does it prove beyond doubt that {p1} personally took that taxi?', 'It conflicts with his alibi that he stayed continuously at the library from 18:00 to 21:00 (a library stay cannot overlap a 19:05 departure from {city1} if he himself left), BUT the receipts alone do not prove beyond doubt that {p1} personally rode the taxi because someone else could have used the receipt/items or carried his coat pocket items — physical card entry and possession of receipts require corroboration linking {p1} physically to the taxi', [('conflict', 6), ('cannot overlap', 4), ('does not prove', 4)]),
   ('uncertain_missing', 'Can we conclude with certainty that {p1} personally swiped the card at 18:12 rather than anyone else?', 'Cannot be determined with absolute certainty from the text alone: librarian {p2} confirmed the card was used at 18:12, but library policy explicitly notes cards can be swiped by a family member borrowing on someone\'s behalf', [('policy', 4), ('Cannot be determined', 4)])]),

 ('en_bakery', 'en', 'Commercial bakery fermentation temperature windows',
  "Bakery {org1} follows fermentation sheet F-6: sourdough bulk fermentation yields best volume when dough temperature stays between 24°C and 26°C for 4 hours; if dough temperature exceeds 29°C for over 30 minutes, yeast activity peaks early and flavor acidifies, requiring a reduced bake schedule. Baker {p1} set the dough warmer to 25°C at 05:00. At 06:15 baker {p2} opened the warmer door for cleaning and accidentally bumped the thermostat dial to 31°C. The probe logged 30.5°C continuously from 06:25 to 07:10. Head baker {p3} tastes one sample loaf every afternoon.",
  [('time_change', 'How did the thermostat setting and dough temperature change between 05:00 and 07:10?', 'At 05:00 baker {p1} set the dough warmer to 25°C; after baker {p2} bumped the dial at 06:15, the thermostat went to 31°C and the probe recorded 30.5°C continuously from 06:25 to 07:10 (a 45-minute interval above 29°C)', [('05:00', 3), ('06:15', 3), ('06:25', 3), ('07:10', 3)]),
   ('merge_facts', 'Does the dough temperature exposure from 06:25 to 07:10 meet the F-6 criterion for early yeast peak and flavor acidification?', 'Yes: probe temperature was 30.5°C (> 29°C) continuously from 06:25 to 07:10, which is 45 minutes — exceeding the 30-minute threshold stated in F-6 — so F-6 says yeast activity peaks early and flavor acidifies, requiring a reduced bake schedule', [('exceeding', 4), ('requiring', 2), ('Yes', 4)]),
   ('long_range_ref', 'Who originally set the warmer to 25°C earlier that morning, and whose accidental bump changed it later?', 'It was originally set to 25°C at 05:00 by baker {p1}; later at 06:15 baker {p2} accidentally bumped the thermostat dial during cleaning, raising it to 31°C', [('set', 1), ('bumped', 2)])]),

 ('en_garden', 'en', 'Botanical greenhouse irrigation schedule',
  "Botanical garden {org1} grows two collections in greenhouse G-{n1}. Care manual M-2 states: orchids in Collection O must be watered only in the morning (before 10:00) when substrate is dry; ferns in Collection F require consistently moist substrate and can be watered in the afternoon. Gardener {p1} watered Collection O at 16:30 on Tuesday while the substrate was already wet from morning rain drip. Gardener {p2} watered Collection F at 14:00 the same day when its top layer had started to dry. Botanist {p3} reviews plant health on Fridays.",
  [('conflict_detect', 'Was gardener {p1}\'s watering of Collection O compatible with manual M-2?', 'No, it violated two conditions of M-2 simultaneously: Collection O orchids must be watered only in the morning before 10:00 and only when substrate is dry, whereas {p1} watered at 16:30 (afternoon) while the substrate was already wet from morning rain drip', [('violated', 4), ('only', 4), ('16:30', 3)]),
   ('compose_multi', 'Compare the watering actions of gardener {p1} and gardener {p2}: which collection did each water and at what time?', 'Gardener {p1} watered Collection O (orchids) at 16:30 on Tuesday; gardener {p2} watered Collection F (ferns) at 14:00 the same day', [('Collection O', 0), ('Collection F', 0), ('16:30', 3), ('14:00', 3)]),
   ('uncertain_missing', 'Will the orchids definitely die from that single watering?', 'Cannot be determined: M-2 specifies optimal care conditions and violation risks, but the passage provides no causal rule stating a single off-schedule watering causes death and gives no subsequent plant-mortality observation', [('Cannot be determined', 4), ('no', 4)])]),

 ('en_software_sec', 'en', 'Security key rotation and certificate revocation',
  "Security team at {org1} follows policy SEC-10: when a signing private key is suspected leaked, the security lead must revoke the old certificate immediately, publish a CRL entry, and issue a new key pair; revoking the certificate alone without issuing a new key pair leaves signing services unable to sign new releases. On Monday at 09:00 security lead {p1} confirmed the signing key might have been exposed in a public CI log. At 09:15 {p1} revoked certificate CERT-{n1} and published its CRL serial. However, no new key pair was generated until Wednesday 11:00, when engineer {p2} created keypair NEW-{n2}. Release manager {p3} attempted to sign build B-{n3} on Tuesday afternoon.",
  [('time_change', 'Trace the timeline of key revocation and new key creation from Monday 09:00 to Wednesday 11:00.', 'Monday 09:00 {p1} confirmed possible private-key exposure; Monday 09:15 {p1} revoked CERT-{n1} and published its CRL entry; between Monday 09:15 and Wednesday 11:00 no new key pair existed, until Wednesday 11:00 when engineer {p2} created keypair NEW-{n2}', [('Monday', 3), ('Wednesday', 3), ('revoked', 3)]),
   ('merge_facts', 'Applying policy SEC-10 to the state between Monday 09:15 and Wednesday 11:00, what was expected to happen to release signing attempts such as {p3}\'s Tuesday attempt?', 'Signing services would be unable to sign new releases during that window: SEC-10 explicitly states revoking the certificate alone without issuing a new key pair leaves signing services unable to sign new releases, and no new keypair existed until Wednesday 11:00 (so {p3}\'s Tuesday afternoon signing attempt would fail to produce a valid new signature)', [('until', 4), ('leaves', 2), ('no new keypair', 4)]),
   ('conflict_detect', 'Is it correct to say SEC-10 was fully executed on Monday morning within 15 minutes?', 'No, it conflicts with SEC-10: SEC-10 requires three actions upon suspected leak (revoke old certificate, publish CRL entry, AND issue a new key pair), whereas on Monday only revocation and CRL publication were done and the new key pair was not created until Wednesday 11:00 — incomplete execution of SEC-10 on Monday', [('conflict', 6), ('AND', 4), ('until Wednesday', 3)])]),

 ('en_marine', 'en', 'Oceanographic buoy mooring drift analysis',
  "Research institute {org1} deployed buoy B-{n1} anchored at nominal station {city1} coordinates. Telemetry specification S-2 states: the mooring chain is rated to hold within 300 meters of nominal position under currents up to 2.0 knots; beyond 2.5 knots current speed, mooring excursion above 800 meters is expected. On Tuesday at 06:00 current speed was 1.4 knots and buoy position was 140 m from nominal; at 12:00 current reached 2.8 knots and position offset grew to 920 m. Scientist {p1} emailed colleague {p2}: 'at 1.4 knots our buoy stayed inside spec, and once current exceeded 2.5 knots the 800-meter excursion threshold was exceeded too'.",
  [('merge_facts', 'Check scientist {p1}\'s email claim against the measured current speeds and position offsets using specification S-2.', 'Both parts of {p1}\'s claim are correct: at 06:00 current speed was 1.4 knots (below the 2.0-knot spec limit) and position offset was 140 m (well inside the 300-meter allowance); at 12:00 current speed was 2.8 knots (above 2.5 knots) and position offset was 920 m (above the expected 800-meter excursion threshold) — both statements agree with S-2', [('both', 1), ('agree', 4)]),
   ('time_change', 'Quantify how current speed and buoy position offset changed from 06:00 to 12:00.', 'Current speed increased from 1.4 knots at 06:00 to 2.8 knots at 12:00 (doubled, +1.4 knots), while position offset from nominal grew from 140 m to 920 m (+780 m increase)', [('06:00', 3), ('12:00', 3), ('increased', 1)]),
   ('uncertain_missing', 'Did the mooring chain break at 12:00?', 'Cannot be determined: a 920 m offset is consistent with mooring excursion above 800 m expected by S-2 under currents above 2.5 knots; exceeding the expected excursion distance does not by itself prove chain breakage, and no break-tension sensor or recovery report is given', [('Cannot be determined', 4), ('not by itself', 4)])]),

 ('en_publishing', 'en', 'Academic journal peer-review conflict of interest',
  "Journal {org1} editorial policy E-3 states: a reviewer must decline a manuscript if they co-authored a paper with any of its authors within the past 36 months, or if they work at the same department as a listed author; financial funding from the same broad agency is not by itself a conflict. Editor {p1} assigned manuscript MS-{n1} to reviewer {p2}. Reviewer {p2} submitted a detailed report without disclosing that he co-authored a conference paper with first author {p3} fourteen months ago. Managing editor {p4} discovered the overlap from an online CV two weeks later.",
  [('merge_facts', 'According to policy E-3, should reviewer {p2} have declined manuscript MS-{n1}, and why?', 'Yes, {p2} was required to decline: E-3 requires declining if the reviewer co-authored any paper with any author within the past 36 months, and {p2} co-authored a conference paper with first author {p3} only fourteen months ago (well within 36 months), yet {p2} did not disclose it and reviewed anyway', [('within', 4), ('required', 4), ('co-authored', 0)]),
   ('time_change', 'How does "fourteen months ago" compare to the policy\'s "past 36 months" window?', 'Fourteen months is shorter than 36 months (14 < 36, less than half of the 36-month lookback window), so the co-authorship falls squarely inside the policy\'s temporal restriction window', [('fourteen months', 3), ('36 months', 3)]),
   ('uncertain_missing', 'Does the text state whether managing editor {p4} rejected or withdrew reviewer {p2}\'s report after finding the CV?', 'Cannot be determined: the passage states when and how {p4} discovered the overlap (from an online CV two weeks later) but never states what administrative action {p4} subsequently took', [('never states', 4), ('Cannot be determined', 4)])]),

 ('en_robotics', 'en', 'Warehouse robot collision avoidance zones',
  "Warehouse {org1} zones its floor into A (high-speed robot lane) and B (human picking aisle). Safety rule Z-5 states: robots may travel above 1.5 m/s only inside zone A when all light-curtain gates are closed; if any light-curtain gate opens, every robot in zone A must decelerate to below 0.3 m/s within 0.5 seconds; robots never enter zone B during picking shifts. On Wednesday at 15:20, light-curtain gate G-3 opened. Robot {p1} slowed from 2.0 m/s to 0.2 m/s in 0.3 seconds, while robot {p2} maintained 1.8 m/s for another 2 seconds before stopping. Supervisor {p4} reviewed the video that evening.",
  [('compose_multi', 'Compare robot {p1}\'s response and robot {p2}\'s response to the gate G-3 opening at 15:20.', 'Robot {p1} responded within specification by slowing from 2.0 m/s to 0.2 m/s (below 0.3 m/s) in 0.3 seconds (within 0.5 s); robot {p2} failed to respond promptly by maintaining 1.8 m/s (well above 0.3 m/s) for another 2 seconds before stopping', [('robot {p1}', 0), ('robot {p2}', 0), ('15:20', 3)]),
   ('merge_facts', 'Which robot violated safety rule Z-5 after gate G-3 opened, and what specific threshold did it breach?', 'Robot {p2} violated rule Z-5: after any light-curtain gate opens, every robot in zone A must decelerate to below 0.3 m/s within 0.5 seconds, but {p2} kept moving at 1.8 m/s for another 2 seconds (four times the allowed response time and six times the speed limit)', [('must', 4), ('within', 4), ('violated', 6)]),
   ('time_change', 'What were the two time intervals involved in robot {p2}\'s stopping sequence after 15:20?', 'Gate G-3 opened at 15:20; robot {p2} kept 1.8 m/s for 2 additional seconds (beyond the 0.5 s limit by 1.5 seconds) and only then stopped', [('15:20', 3), ('2 seconds', 3)])]),

 ('en_energy_retrofit', 'en', 'Building HVAC retrofit verification',
  "Engineering firm {org1} retrofitted the HVAC system of office tower {tower} in {city1}. Contract clause H-2 pays a bonus only if two conditions are simultaneously verified in a 30-day post-retrofit audit: average electricity use drops by at least 20% compared to the prior baseline, and occupant thermal comfort complaints do not increase by more than 5 cases. Prior monthly baseline electricity was 100,000 kWh and baseline monthly complaints were 40. After retrofit, month-one electricity dropped to 72,000 kWh, while logged comfort complaints were 46.",
  [('compose_multi', 'Evaluate each of the two bonus conditions in contract H-2 separately against the post-retrofit measurements.', 'Condition 1 (electricity drop >= 20%) is MET: consumption fell from 100,000 kWh to 72,000 kWh, a reduction of 28,000 kWh = 28% (28% >= 20%). Condition 2 (comfort complaints increase <= 5 cases) is NOT met: complaints rose from 40 to 46, an increase of 6 cases (6 > 5)', [('electricity', 1), ('complaints', 1), ('30-day', 3)]),
   ('merge_facts', 'Combining clause H-2 with the two evaluated conditions, is the 28% electricity saving sufficient to earn the bonus?', 'No, the bonus is not earned: clause H-2 explicitly requires BOTH conditions to be simultaneously verified ("only if two conditions are simultaneously verified"), and although electricity savings of 28% exceed 20%, comfort complaints increased by 6 cases which exceeds the allowed +5-case limit — failure of one conjunct defeats the conjunction', [('only if', 4), ('Both', 4), ('AND', 4), ('not earned', 4)]),
   ('uncertain_missing', 'Will the second audit month also fail the bonus test?', 'Cannot be determined: clause H-2 refers to a 30-day audit (and the text gives month-one results), but provides no data or predictive model for future months\' electricity or complaint counts, so future months cannot be determined', [('Cannot be determined', 4), ('no data', 4)])]),

 ('en_language', 'en', 'Language school placement and prerequisite chains',
  "Language institute {org1} offers levels A1, A2, B1, B2 in order. Placement rule P-1 states: a student enters level B1 directly only if they pass the A2 exit test with at least 80 points; passing the B1 exit test (score >= 70) is required to enroll in B2. Student {p1} took the A2 exit test and scored {n1} (higher than 80). Student {p2} scored 62 on the A2 exit test and scored 75 on the B1 exit test taken on the same day (special permission). Teacher {p3} advises placement schedules.",
  [('merge_facts', 'Can student {p1} enter B1 directly under rule P-1, and can student {p2} enroll in B2 solely by citing their B1 score of 75 under the prerequisite rules stated?', 'Student {p1} can enter B1 directly because A2 score {n1} exceeds the required 80-point threshold in P-1. Student {p2} meets the numeric B1-exit threshold for B2 (75 >= 70) under the special permission explicitly stated (B1 exit taken on same day by special permission), so the B2 numeric prerequisite (>=70 on B1 exit) is satisfied; however whether general placement policy allows skipping sequential progression beyond stated rules is not further specified', [('only if', 4), ('required', 4), ('exceeds', 1)]),
   ('time_change', 'What scores did student {p2} obtain on the A2 exit test and B1 exit test respectively, and when were they taken?', 'Student {p2} scored 62 on the A2 exit test and 75 on the B1 exit test, both taken on the same day (with special permission for the B1 exit test)', [('same day', 3), ('62', 1), ('75', 1)]),
   ('long_range_ref', 'Earlier in the policy, what minimum score on which exam is required to enter level B1 directly?', 'A minimum score of 80 points on the A2 exit test (rule P-1 at the start states: enter level B1 directly only if passing the A2 exit test with at least 80 points)', [('80', 1), ('A2 exit', 0)])]),

 ('en_fishery', 'en', 'Fishery quota reporting discrepancy',
  "Fishery authority {org1} sets a seasonal catch limit of {n1} tonnes for vessel fleet F-{n2}. Regulation FISH-8 requires: if cumulative reported landings reach 90% of the seasonal limit, fishing within that fleet area must close within 48 hours until an official quota extension is issued by director {p1}. On May 12, electronic logbooks summed to {n2_val} tonnes (equal to 94% of the limit). Harbour master {p2} claimed 'paper logbooks show only 80%, so we ignore electronic entries'. Vessel captain {p3} filed no extension request.",
  [('merge_facts', 'Using the electronic logbook total ({n2_val} tonnes) and regulation FISH-8, should fishing be closed and what deadline applies?', 'Yes, closure is required: {n2_val} tonnes is 94% of the {n1}-tonne limit, which exceeds the 90% trigger threshold stated in FISH-8; once cumulative landings reach 90%, fishing must close within 48 hours until director {p1} issues an official quota extension (and captain {p3} filed no extension request)', [('90%', 4), ('within 48 hours', 4), ('until', 4)]),
   ('conflict_detect', 'Do harbour master {p2}\'s paper-logbook figure (80%) and the electronic logbook sum (94%) agree?', 'No, they conflict numerically: 80% of the limit and 94% of the limit are different cumulative landing totals, so the two record sets report inconsistent quantities of landed catch (a discrepancy requiring reconciliation of which logs are official/complete)', [('conflict', 6), ('94%', 1), ('80%', 1)]),
   ('uncertain_missing', 'From the text alone, which logbook set is guaranteed by law to be the sole legal measurement instrument?', 'Cannot be determined from the provided text alone: FISH-8 as quoted uses cumulative reported landings and specifies closure duties, but does not state a tie-breaking statutory hierarchy between paper logbooks and electronic logbooks', [('Cannot be determined', 4), ('not state', 4)])]),

 ('en_piano', 'en', 'Concert piano humidity tuning stability',
  "Concert hall {org1} keeps piano K-{n1} for recitals. Technician manual T-5 states: tuning pitch stability holds best when relative humidity remains between 42% and 55%; when relative humidity drops below 35% for more than 6 hours, soundboard wood contracts and strings go flat, requiring a full re-tune before performance. On Thursday at 08:00 hall humidity was 50%; a humidifier broke and humidity fell to 31% from 09:00 to 17:00. Piano tuner {p1} wrote 'no tuning needed, wood does not react in one day'. Concert manager {p2} scheduled a public recital for Thursday at 19:30.",
  [('merge_facts', 'Apply manual T-5 to the measured humidity history of Thursday: does piano K-{n1} require a full re-tune before the 19:30 recital?', 'Yes, a full re-tune is required before performing: humidity dropped to 31% (below the 35% threshold) and stayed there continuously from 09:00 to 17:00 (8 hours, exceeding the 6-hour limit in T-5), which causes soundboard contraction and strings going flat, requiring a full re-tune before performance at 19:30', [('below 35%', 4), ('6 hours', 4), ('requiring', 2)]),
   ('conflict_detect', 'Does piano tuner {p1}\'s assertion conflict with technician manual T-5?', 'Yes, it conflicts directly: {p1} says "no tuning needed" because wood does not react in one day, whereas T-5 explicitly states contraction and pitch drop occur after more than 6 hours below 35% RH (and this lasted 8 hours), requiring a full re-tune before performance', [('conflict', 6), ('6 hours', 4), ('8 hours', 3)]),
   ('time_change', 'What were the humidity values and exact low-humidity interval on Thursday?', 'Relative humidity started at 50% at 08:00 (inside the optimal 42%–55% band), then fell to 31% and remained at 31% continuously from 09:00 to 17:00 (an 8-hour stretch below 35%)', [('50%', 1), ('31%', 1), ('09:00', 3), ('17:00', 3)])]),

 ('en_optics', 'en', 'Laser alignment interlock safety',
  "Optics laboratory {org1} operates a 40-watt laser bench. Interlock procedure I-4 states: the laser emission shutter opens only if the enclosure door is closed AND the beam dump block is seated in position D2; if either condition becomes false, the shutter closes automatically within 10 ms and an alarm buzzer sounds. At 10:05 researcher {p1} opened the enclosure door to adjust a mirror. The interlock log recorded: shutter closed at 10:05:00.004 and alarm buzzer active, while beam dump remained seated at D2 the entire time. Researcher {p2} asked why the laser shut off when the beam dump never moved.",
  [('merge_facts', 'Explain to {p2} using logical conjunction why opening the door shut down emission even though the beam dump stayed at D2.', 'Because I-4 uses a conjunction (door closed AND beam dump at D2) and explicitly states that if EITHER condition becomes false the shutter closes automatically within 10 ms; opening the enclosure door made the first conjunct false, which suffices to trigger shutter closure (it is not necessary for the beam dump to move for the rule to fire)', [('AND', 4), ('EITHER', 4), ('or', 4), ('suffices', 4)]),
   ('time_change', 'Was the shutter response time compliant with the 10 ms requirement?', 'Yes, compliant: door opened at 10:05:00 and shutter closed at 10:05:00.004, which is 0.004 seconds = 4 milliseconds, well within the 10 ms maximum allowed by procedure I-4', [('10 ms', 4), ('4 milliseconds', 1), ('10:05:00.004', 3)]),
   ('uncertain_missing', 'Did any laser radiation escape the enclosure during those 4 milliseconds?', 'Cannot be determined: the text reports shutter closure timing and door state, but gives no optical power meter readings inside or outside the enclosure and does not state how fast the laser internal emission ramp-down was compared to the mechanical shutter', [('Cannot be determined', 4), ('no', 4)])]),

 ('en_insurance', 'en', 'Travel insurance weather cancellation clauses',
  "Travel insurer {org1} policy T-9 covers trip cancellation under two conditions: the airline cancels the flight for a documented severe-weather reason, AND the insured traveler notifies the insurer within 72 hours of cancellation notice. Policy T-9 explicitly excludes cancellations caused by a traveler voluntarily rebooking onto an earlier flight for personal convenience. Customer {p1} received airline cancellation notice for storm F-2 at noon on June 2. {p1} phoned {org1} at 15:00 on June 3 to report the cancellation (within 72 hours). Adjuster {p2} denied the claim citing 'you once changed flights in 2019'. Team supervisor {p3} reviews appeals every 14 days.",
  [('compose_multi', 'Under policy T-9, what are the two conjunctive conditions required for weather-cancellation coverage, and were both met by {p1}\'s facts?', 'Required conditions: (1) the airline cancels the flight for a documented severe-weather reason (storm F-2 cancellation notice from airline), and (2) the insured traveler notifies the insurer within 72 hours of cancellation notice ({p1} called June 3 at 15:00 after receiving notice at noon on June 2, only ~27 hours later, well within 72 hours). Both stated conditions were satisfied by the facts given', [('72 hours', 4), ('within', 4), ('AND', 4)]),
   ('conflict_detect', 'Does adjuster {p2}\'s stated denial reason relate to any exclusion listed in policy T-9?', 'No, the stated reason is irrelevant to T-9: {p2} cited an unrelated 2019 flight change, whereas T-9\'s exclusion is specifically for the CURRENT trip being cancelled due to a traveler voluntarily rebooking onto an earlier flight for personal convenience — and here the airline cancelled for a storm, with no voluntary early rebooking stated. Citing a 2019 change is unsupported by T-9\'s text', [('irrelevant', 6), ('exclusion', 4), ('T-9', 4)]),
   ('uncertain_missing', 'Can we say with certainty that {org1} will win an appeal review on day 14?', 'Cannot be determined: while policy T-9 as quoted supports {p1}\'s eligibility and {p2}\'s stated reason is off-policy, the text gives no details on {org1}\'s internal appeal decision process or final binding review outcome by supervisor {p3}', [('Cannot be determined', 4), ('no details', 4)])]),
]

# ---------------- 8 HELD-OUT OOD-ONLY BLUEPRINTS (never instantiated in training) ----------------
OOD_BLUEPRINTS = [
 ('ood_zh_aurora', 'zh', '极地极光观测站滤光片轮换（仅OOD测试）',
  "极地站 {org1} 的观测日志写明：当太阳黑子活动指数 Kp 大于 5 且天空云量低于两成时，启用窄带滤光片 F-7 观测极光；若 Kp 大于 5 但云量高于六成，则无论极光是否爆发都不得开启屋顶天窗，以防结霜损坏相机。3 月 14 日晚 22:00，空间天气台预报 Kp 值为 6.8，而站内气象探头记录云量为七成（78%）。值班员 {p1} 执意打开了天窗并装上了 F-7；副站长 {p2} 在 23:15 赶来关上了天窗。站史陈列牌上还写着：首任站长 {p4} 在 1982 年冬天手动拍摄了第一张本站极光照片。",
  [('merge_facts', '依据观测规程中的条件规则，3 月 14 日晚 22:00 是否允许开启天窗？', '不允许：虽然 Kp=6.8 大于 5 满足了第一个条件，但规程明确规定 Kp 大于 5 时若云量高于六成不得开启天窗；实测云量 78%（七成）高于六成，且规则写的是“无论极光是否爆发都不得开启”，所以开启天窗违反条件限制', [('云量', 1), ('不得', 4)]),
   ('conflict_detect', '值班员 {p1} 打开天窗装上 F-7 的操作与规程是否冲突？', '冲突：规程在高云量条件下明确禁止开天窗，{p1}在云量 78% 时打开天窗并装滤光片的行为直接违背了禁令', [('冲突', 6), ('天窗', 4)]),
   ('time_change', '3 月 14 日从 22:00 到 23:15 天窗状态发生了什么变化？', '22:00 值班员{p1}打开了天窗（并装上 F-7），到 23:15 副站长{p2}赶来关上了天窗，天窗状态由开到关维持了约 1 小时 15 分钟', [('22:00', 3), ('23:15', 3)]),
   ('long_range_ref', '材料末尾提到的“首任站长”叫什么名字，他完成本站首张极光照片是在什么时候？', '首任站长是{p4}，他在 1982 年冬天手动拍摄了本站第一张极光照片', [('首任站长', 0), ('1982 年', 3)]),
   ('uncertain_missing', '22:00 至 23:15 天窗打开期间，相机镜头是否已经结霜损坏？', '尚不能确定：规程只说高云量开天窗“以防结霜损坏相机”（说明存在结霜风险），但材料并未给出事后相机检测结果或镜头结霜的实测记录，风险条件成立不等于损坏事实已发生', [('不能确定', 4), ('未给出', 4)])]),

 ('ood_zh_bonsai', 'zh', '珍稀盆景嫁接愈合与断水规则（仅OOD测试）',
  "园艺园 {org1} 的嫁接手册写道：若接穗与砧木的切口形成层对齐面积达到 80% 以上，且术后 48 小时内不浇水也不向切口喷水，则愈伤组织正常形成；一旦术后 12 小时内让切口大量淋水，接口极易感染黑腐。园艺师 {p1} 周一 9 点完成嫁接，测得形成层对齐面积为 92%。但学徒 {p2} 周一晚上 21 点在不知情的情况下用喷壶给接口喷水十分钟。周二早 8 点园艺师 {p1} 检查时发现接口表面有细小水珠。园区记录员 {p3} 在周记里写：“这次嫁接对齐度只有 50%，注定无法成活。”",
  [('time_change', '从周一 9 点到周一 21 点，嫁接切口所处的水分条件发生了什么变化？', '周一 9 点嫁接完成时按规程应处于术后干燥不喷水状态；到了周一晚 21 点（术后第 12 小时整附近，9 点到 21 点恰为 12 小时——注意喷水时长十分钟跨过术后 12 小时临界点），学徒{p2}向切口喷水十分钟，使切口由未沾水变为大量淋水潮湿状态', [('周一 9 点', 3), ('21 点', 3), ('12 小时', 3)]),
   ('merge_facts', '仔细核对时间点（9 点嫁接，21 点开始喷水十分钟）：这次喷水是否完全落在“术后 12 小时以内”这一高风险窗口内？', '不完全落在 12 小时以内（需要精确区分边界）：术后 12 小时整恰好是 21:00；学徒从 21:00 开始喷水十分钟（持续至 21:10），只有 21:00 这一起始瞬间落在第 12 小时边界上，其余九分钟处于术后 12 小时之后。因此不能简单说“全部发生在 12 小时以内”，但紧贴临界点增加了感染风险，严格按时间区间计算需说明喷水跨越了第 12 小时界限', [('12 小时', 3), ('21:00', 3), ('严格', 4)]),
   ('conflict_detect', '记录员 {p3} 周记中“对齐度只有 50%”与 {p1} 实测的“对齐面积为 92%”是否矛盾？', '矛盾：针对同一次周一完成的嫁接，{p1}实测形成层对齐面积为 92%，而{p3}周记写对齐度只有 50%，同一指标数值相差 42 个百分点，两个数值记录不能同时正确', [('矛盾', 6), ('92%', 1), ('50%', 1)]),
   ('uncertain_missing', '这棵接穗最终能否成活？', '尚不能确定：虽然对齐面积 92% 满足良好愈合条件、术后紧贴 12 小时边界喷了十分钟水存在感染风险，但材料没有后续数周的愈伤组织观察结果或成活率诊断，既不能说“注定无法成活”（{p3}在 92% 对齐度下说这话毫无依据），也不能保证一定成活', [('尚不能确定', 4), ('没有后续', 4)])]),

 ('ood_zh_cipher', 'zh', '档案密码转盘校准日志（仅OOD测试）',
  "档案馆 {org1} 的机械密码柜使用三转盘装置。操作手册写明：转盘 A、B、C 的出厂初始刻度分别为 11、22、33；只有先顺时针转满三圈，再将 A 停在奇数刻度、B 停在偶数刻度，锁舌才会弹开；若最后一步转动 C 盘时带动了联动轴，则 A 盘刻度会被连带偏移 +4。档案员 {p1} 中午记录：他将 A 拨到 15、B 拨到 20、C 拨到 33 并确认锁舌弹开。但监控员 {p2} 在交接记录里写“我看到 {p1} 早上并没有先顺时针转满三圈，直接拨了数字”。",
  [('compose_multi', '若联动轴确实在转动 C 盘时被带动，导致 A 盘从原本设定的刻度被连带偏移 +4 后最终停在 15，那么转动 C 盘前 A 盘原本停在哪个刻度？', '原本停在刻度 11（因为 A 最终读数 = 原刻度 + 4 = 15，反推原刻度 = 15 − 4 = 11；注意 11 也是手册给出的出厂初始刻度）', [('A', 0), ('偏移', 1), ('+4', 1)]),
   ('conflict_detect', '按手册规则“B 停在偶数刻度”，{p1}中午记录的 B=20 是否符合该条件？若{p2}说的“没先转满三圈”属实，又与锁舌已弹开的事实构成什么关系？', 'B=20 是偶数，符合“B 停在偶数刻度”这一条件；但若{p2}“没有先顺时针转满三圈”的证词属实，就与手册“只有先顺时针转满三圈……锁舌才会弹开”的必要条件及{p1}所述“锁舌弹开”的观察结果之间存在冲突（要么{p2}观察有误、要么锁具另有旁路机械故障，二者必居其一）', [('B', 0), ('三圈', 4), ('弹开', 2)]),
   ('uncertain_missing', '根据现有记录，能否断定是锁具内部机械故障导致未转三圈也弹开？', '尚不能确定：只出现了{p2}单方面证词与结果并存的情况，没有维修拆解记录、锁具故障代码或其他独立目击者证词，无法排除{p2}看错或未看到开头转动过程的可能', [('尚不能确定', 4), ('没有', 4)])]),

 ('ood_zh_wind', 'zh', '风电场叶片结冰停机阈值（仅OOD测试）',
  "风电场 {org1} 的风机控制规程写明：当风速高于 22 m/s 或叶片结冰厚度超过 3 毫米时，风机必须自动切出停机保护；当风速介于 4 至 22 m/s 且结冰厚度小于 0.5 毫米时，风机保持额定发电。周三 15:00，气象塔测得风速 18 m/s，无人机巡检测得 7 号风机叶片结冰厚度为 0.4 毫米。周三 15:40，风速变为 24 m/s，另一台巡检员却用老仪器测得 7 号机结冰厚度为 0.3 毫米，并在群里发消息说“结冰没变厚，不用停机”。",
  [('merge_facts', '15:40 时，依据风速 24 m/s 这一读数，7 号风机按规程是否必须停机？', '必须停机：规程用的是“风速高于 22 m/s 或结冰厚度超过 3 毫米”的“或”（析取）条件，只要满足其中任意一个就必须切出停机；15:40 风速 24 m/s 已经超过 22 m/s，因此即使结冰厚度读数低于 3 毫米，也必须停机，巡检员“结冰没变厚就不用停机”的说法忽略了风速触发项', [('或', 4), ('必须', 4), ('超过 22', 4)]),
   ('conflict_detect', '巡检员“不用停机”的建议与 15:40 的风机控制规程是否冲突？', '冲突：15:40 风速已达 24 m/s（>22 m/s），规程规定必须自动切出停机保护，而巡检员以结冰厚度未增为由主张不停机，遗漏了风速超限的强制停机条件', [('冲突', 6), ('或', 4)]),
   ('time_change', '周三 15:00 到 15:40 风速如何变化，风机状态按规程应如何随之改变？', '风速从 15:00 的 18 m/s（处于 4–22 m/s 正常区间，结冰 0.4 mm < 0.5 mm，保持额定发电）升到 15:40 的 24 m/s（超过 22 m/s 停机阈值，按规程应自动切出停机）——风机状态由额定发电转为必须停机保护', [('15:00', 3), ('15:40', 3), ('18 m/s', 1), ('24 m/s', 1)]),
   ('long_range_ref', '15:00 时提到的那台无人机巡检测得的结冰厚度数值是多少？这个数值属于几号风机？', '15:00 无人机巡检测得的结冰厚度为 0.4 毫米，属于 7 号风机（15:40 老仪器测得的 0.3 毫米是另一台仪器在不同时间的读数）', [('无人机', 0), ('7 号风机', 0)])]),

 ('ood_en_clockwork', 'en', 'Clockwork observatory escapement regulation (OOD only)',
  "At Horological Institute {org1}, master clock M-{n1} is regulated by rule H-3: the pendulum amplitude must stay between 1.8 and 2.2 degrees for accurate timekeeping; if oil viscosity on the escapement wheel rises above specification due to cold below 12°C, friction increases and amplitude drops below 1.8 degrees unless the auxiliary weight is raised by two ratchet notches. On January 4 at 06:00 the clock room temperature fell to 9°C. Keeper {p1} recorded pendulum amplitude at 1.4 degrees. Keeper {p2} wrote in the margin 'temperature was 16°C at 06:00, so cold cannot be the cause'. The auxiliary weight mechanism is maintained by senior mechanic {p3}, who only works Wednesdays.",
  [('merge_facts', 'Using rule H-3 with a measured room temperature of 9°C, is a drop in pendulum amplitude below 1.8 degrees mechanistically expected unless an adjustment is made?', 'Yes, expected under H-3: temperature 9°C is below the 12°C threshold, which increases oil viscosity and friction, causing amplitude to drop below 1.8 degrees unless the auxiliary weight is raised by two ratchet notches; the recorded amplitude 1.4 degrees matches that mechanism (assuming friction is the active cause)', [('below 12°C', 4), ('unless', 4), ('drops below', 2)]),
   ('conflict_detect', 'Do keeper {p1}\'s and keeper {p2}\'s temperature statements for 06:00 agree?', 'No, they directly conflict: {p1}\'s log context gives clock-room temperature 9°C at 06:00, while {p2} wrote "temperature was 16°C at 06:00" — 9°C and 16°C cannot both be the same room temperature at the exact same time 06:00', [('conflict', 6), ('9°C', 1), ('16°C', 1)]),
   ('long_range_ref', 'Who is the senior mechanic responsible for the auxiliary weight mechanism, and on which day of the week does that person work?', 'The senior mechanic responsible is {p3}, and {p3} only works on Wednesdays (stated at the end of the passage, whereas the amplitude problem was measured on January 4)', [('mechanic', 0), ('Wednesdays', 3)]),
   ('uncertain_missing', 'If January 4 is a Friday, was the senior mechanic on duty on January 4 to perform the ratchet adjustment?', 'Cannot be determined as stated without the calendar-day premise: the question supposes January 4 is a Friday, and since the text states {p3} only works Wednesdays, under the premise "January 4 is a Friday" {p3} would NOT be on duty on January 4 (given the hypothetical premise, answer: not on duty)', [('not on duty', 3)])]),

 ('ood_en_reef', 'en', 'Coral reef temperature logging protocol (OOD only)',
  "Marine station {org1} monitors coral plot R-{n1}. Protocol R-5 states: when sea-surface temperature exceeds 30.5°C for at least 5 consecutive days, a bleaching-alert Level 2 is issued and diver surveys are suspended to avoid adding stress to corals; if temperature drops back below 29.8°C for 3 consecutive days, Level 2 is lifted. Loggers recorded 31.2°C from August 1 through August 6 (6 consecutive days), then 29.1°C on August 7, August 8 and August 9. Diver coordinator {p1} sent boats out to survey on August 8 'because I thought it cooled down already', while chief scientist {p2} insisted the alert remained active on August 8.",
  [('time_change', 'Summarize sea-surface temperatures and threshold crossings from August 1 to August 9.', 'Temperature was 31.2°C (>30.5°C) continuously from August 1 through August 6 (6 days, exceeding the 5-day alert trigger); then temperature dropped to 29.1°C (<29.8°C) on August 7, August 8 and August 9 (three consecutive days below 29.8°C)', [('August 1', 3), ('August 6', 3), ('August 7', 3), ('29.1', 1)]),
   ('merge_facts', 'According to Protocol R-5, was Level 2 bleaching alert still active on August 8, and were diver surveys permitted that day?', 'Yes, Level 2 was still active on August 8 and diver surveys were still suspended: Level 2 was triggered by Aug 1–6 (>30.5°C for >=5 consecutive days) and is lifted only after temperature drops below 29.8°C for 3 consecutive days; on August 8 only two days (Aug 7 and Aug 8) of cooling had elapsed, so the 3-day lifting condition was not yet met (it completes after Aug 9). Therefore chief scientist {p2} is right that the alert remained active on Aug 8, and {p1} sending boats on Aug 8 violated the survey suspension', [('still active', 4), ('3 consecutive days', 4), ('suspended', 4)]),
   ('conflict_detect', 'Who is right about whether the alert was active on August 8 — diver coordinator {p1} or chief scientist {p2}?', 'Chief scientist {p2} is right: the alert required 3 consecutive days below 29.8°C to lift, and on August 8 only Aug 7 and Aug 8 (2 days) had completed below 29.8°C; {p1}\'s assumption that cooling down immediately lifted the alert is inconsistent with R-5', [('conflict', 6), ('3 consecutive', 4), ('right', 1)])]),

 ('ood_en_vault', 'en', 'Data vault dual-custody access log (OOD only)',
  "Data vault {org1} enforces dual-custody rule V-6: opening the inner vault door requires simultaneous badge swipes within a 15-second window from two authorized custodians on the active roster, and biometric confirmation by security officer {p3}; the outer corridor door requires only a single badge swipe. Active roster on Monday lists custodians {p1} and {p2}. At 14:00 on Monday, corridor log shows a single badge swipe opened the outer door, inner door opened at 14:00:40 after swipes from {p1} at 14:00:30 and {p2} at 14:00:48, and security officer {p3} logged biometric confirmation. Custodian {p2} later claimed 'we opened the inner door alone without any security officer involvement'.",
  [('compose_multi', 'Distinguish the requirements for the outer corridor door versus the inner vault door under rule V-6.', 'Outer corridor door requires only a single badge swipe (which is what the 14:00 corridor log showed); inner vault door requires two active-roster custodian badge swipes within a 15-second window PLUS biometric confirmation by security officer {p3}', [('outer', 1), ('inner', 4), ('dual-custody', 4)]),
   ('merge_facts', 'Check the timestamps of the inner-door swipes against the 15-second window requirement of V-6.', 'Violation of the 15-second window: first swipe by {p1} at 14:00:30 and second swipe by {p2} at 14:00:48 are 18 seconds apart (48 − 30 = 18 seconds > 15 seconds), so they fall outside the allowed 15-second simultaneous window despite the inner door opening at 14:00:40 (note: inner door opening at 14:00:40 also precedes the second swipe timestamp 14:00:48, indicating a log inconsistency)', [('15-second', 4), ('18', 1), ('14:00:48', 3)]),
   ('conflict_detect', 'Compare custodian {p2}\'s later claim with the security log entries, and also note the timestamp ordering anomaly.', 'Multiple conflicts exist: (1) {p2} claims no security officer was involved, but the log explicitly records security officer {p3}\'s biometric confirmation — a direct factual contradiction; (2) the inner door is logged as opening at 14:00:40, before {p2}\'s own badge swipe at 14:00:48 and outside the 15-second window of 14:00:30, so the log timestamps themselves are internally inconsistent or clock-unsynchronized', [('biometric', 0), ('contradiction', 6), ('anomaly', 4)]),
   ('uncertain_missing', 'Does the log prove with certainty that no unauthorized person entered the vault at 14:00?', 'Cannot be determined with certainty: the records show badge swipes from authorized custodians and a biometric confirmation, yet also contain a temporal ordering anomaly (door open at 14:00:40 before swipe at 14:00:48) and the text does not include camera footage or door-contact audit hardware integrity checks ruling out tailgating or clock drift', [('Cannot be determined', 4), ('tailgating', 4)])]),

 ('ood_en_astrolabe', 'en', 'Maritime navigation sight correction log (OOD only)',
  "Sailing vessel {org1} uses a sextant correction table N-2: for altitudes above 40°, apply index error correction first, then subtract dip correction 0.03 degrees per meter of observer eye height, and finally add refraction correction; never apply dip correction twice. Navigator {p1} measured Sun altitude 45.20° at noon with eye height 4 meters. Cadet {p2} computed: 45.20° minus dip (4 × 0.03° = 0.12°) = 45.08°, then subtracted dip again to get 45.00° and reported 45.00° as the corrected sight. Captain {p3} cross-checked the table and stated the true dip-only subtraction is just 0.12°.",
  [('merge_facts', 'According to table N-2 (ignoring index/refraction values since they are not numerically specified), is Cadet {p2}\'s result of 45.00° computed according to the rules?', 'No, {p2} violated the explicit prohibition "never apply dip correction twice": dip at eye height 4 m is 4 × 0.03° = 0.12°, and subtracting it twice gave 45.20° − 0.24° = 44.96° (note: 45.20° − 0.12° = 45.08°, and 45.08° − 0.12° = 44.96°, whereas {p2} wrote 45.00° which also contains an arithmetic slip!). Correct arithmetic for double dip is 44.96°, and single-dip intermediate value is 45.08°', [('never', 4), ('twice', 6), ('0.12', 1)]),
   ('conflict_detect', 'Identify both arithmetic and procedural issues in {p2}\'s reported number 45.00° compared with {p3}\'s statement "true dip-only subtraction is just 0.12°".', 'Two issues: procedurally {p2} subtracted dip twice (0.24° total dip instead of 0.12°), contradicting N-2; arithmetically 45.20° − 0.24° equals 44.96°, not 45.00° (45.00° is off by another 0.04°). {p3} is right that single dip-only subtraction is 0.12° (giving 45.08° before index/refraction terms)', [('arithmetic', 1), ('contradicting', 6), ('45.08', 1)]),
   ('uncertain_missing', 'What is the exact fully corrected sextant altitude including index error and atmospheric refraction?', 'Cannot be determined: although N-2 lists the order of operations (index error correction, then subtract dip, then add refraction), the passage never provides numeric values for index error correction or refraction correction, only dip is numerically given as 0.03°/m', [('Cannot be determined', 4), ('never provides', 4)])]),
]

def instantiate_bp(r, bp, names_pool, places_pool, orgs_pool, lang, source_kind='manual', ood=False):
    bid, blang, domain, story_tpl, qas = bp
    # Fresh entity slots from given pool (disjoint between train & ood by caller!)
    names = r.sample(names_pool, 5)
    places = r.sample(places_pool, 3)
    orgs = r.sample(orgs_pool, 3)
    y1 = r.randint(1978, 2015)
    n1 = r.choice([4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 18, 20, 25])
    # numeric parameter templates safe per story:
    # ensure n2 > n1 where stories compare thresholds n2 vs n1, or specific ranges appropriate:
    # zh_bank n1 threshold, n2 amount -> handled below by story id specific ranges
    if bid in ('zh_fin',):
        n1 = r.choice([50, 100, 200, 500])
        n2 = n1 + r.choice([10, 20, 50, 80, 150])
    elif bid in ('zh_cold', 'zh_chip', 'zh_water', 'zh_meteor'):
        n1 = r.choice([12, 15, 22, 30])
        n2 = n1 + r.choice([3, 5, 7, 9])
    elif bid == 'en_insurance':
        pass
    elif bid in ('en_fishery',):
        n1 = r.choice([1000, 2000, 5000, 8000])
        n2_val = int(n1 * 0.94)
        n2 = n1 + 500
    elif bid == 'en_biotech':
        n3 = r.choice([200, 500, 1000])
        n4 = n3 + r.choice([40, 120, 300])
        n2 = r.choice([31, 32, 33, 35])
        n1 = r.choice([11, 12, 14, 18])
    elif bid == 'en_energy_retrofit':
        pass
    elif bid == 'en_language':
        n1 = r.choice([82, 85, 88, 91, 94, 97])
    elif bid in ('zh_lab', 'zh_sat', 'zh_farm', 'zh_library'):
        n1 = r.choice([101, 205, 307, 412])
        n2 = n1 + r.choice([5, 12, 20])
        n3 = n2 + r.choice([2, 4])
        n4 = n3 - r.choice([8, 12])
    else:
        n2 = r.choice([25, 40, 60, 80, 95, 120, 160, 240])
        n3 = n2 + r.choice([3, 5, 8, 12, 15])
        n4 = r.choice([10, 15, 20, 35])
    slots = {
        'p1': names[0], 'p2': names[1], 'p3': names[2], 'p4': names[3], 'p5': names[4],
        'city1': places[0], 'city2': places[1], 'city3': places[2],
        'org1': orgs[0], 'org2': orgs[1], 'tower': orgs[2] + '大厦' if lang == 'zh' else orgs[2] + ' Tower',
        'n1': n1, 'n2': n2, 'n3': n3 if isinstance(n3, int) else 35, 'n4': n4 if isinstance(n4, int) else 20,
        'n2_val': locals().get('n2_val', int(n1 * 0.94)),
    }
    # Fix zh_meteor specific numeric comparisons inside text? zh_meteor uses hardcoded 4.2 etc in story — fine!
    ctx = story_tpl.format(**slots).replace('{ p1 }', slots['p1'])
    syn_map_zh = [('明确写明', '清楚写明'), ('因此', '所以'), ('导致', '引起'), ('此外', '另外'), ('必须', '务必'), ('已经', '早已'), ('仍然', '依然'), ('规定', '约定')]
    syn_map_en = [('states', 'specifies'), ('because', 'since'), ('therefore', 'thus'), ('however', 'nevertheless'), ('immediately', 'at once'), ('confirms', 'verifies')]
    out = []
    # Pick all QA items in this story (each covers a specific ability)
    for (abil, q_tpl, a_tpl, cue_list) in qas:
        q = q_tpl.format(**slots)
        a = a_tpl.format(**slots)
        st = style_pick(r)
        # Build pair_text by applying safe meaning-preserving lexical synonyms to story context
        pctx = ctx
        pool = syn_map_zh if lang == 'zh' else syn_map_en
        for a_w, b_w in pool:
            if r.random() < 0.55:
                pctx = pctx.replace(a_w, b_w)
        cues = []
        for sub, cid in cue_list:
            sub_s = str(sub).format(**slots)
            # Only keep cue if literal substring appears in ctx/q (avoid missing sub cue)
            if sub_s in ctx or sub_s in q:
                cues.append((sub_s, cid))
        # also add entity cues
        cues.append((slots['p1'], 0))
        # Build records using sg.mk formatting variants
        rec = sg.mk(ctx, q, a, lang, abil, source_kind, cues, style=st, pair_ctx=pctx, pair_q=q)
        # Clean up prompt_full so it matches the exact `text` prefix before answer:
        txt = rec['text']
        ans_marker_pos = txt.rfind(a)
        if ans_marker_pos >= 0:
            rec['prompt_full'] = txt[:ans_marker_pos]
        rec['pair_text'] = rec['pair_text']  # already full pair string
        rec['sigma'] = 0 if len(ctx) < 330 else (1 if len(ctx) < 620 else 2)
        rec['meta'] = {'blueprint_id': bid, 'domain': domain, 'held_out_ood_only': bool(ood)}
        out.append(rec)
    return out

def style_pick(r):
    return r.choice([0, 1, 3])

def generate_manual_train(r, count, names_tr, places_tr, orgs_tr):
    out = []
    # round-robin over blueprints to balance domains and abilities, skip adversarial messy zh_arch conflict if poor? keep clean ones
    bps = list(TRAIN_BLUEPRINTS)
    while len(out) < count:
        bp = r.choice(bps)
        recs = instantiate_bp(r, bp, names_tr, places_tr, orgs_tr, bp[1], source_kind='manual', ood=False)
        if recs:
            out.append(r.choice(recs))
        if len(out) % 5000 == 0 and len(out) > count:
            break
    return out[:count]

def generate_manual_ood(r, per_ability=80):
    # Use ONLY the 8 held-out blueprints + held-out OOD entity pools
    out = []
    bps = OOD_BLUEPRINTS
    # Also hold out 4 training blueprints' template structures for style OOD? Main OOD separation is via held-out blueprints + disjoint entity pools
    for bp in bps:
        for _ in range(400):
            recs = instantiate_bp(r, bp, sg.ZH_NAMES_OOD if bp[1] == 'zh' else sg.EN_NAMES_OOD,
                                  sg.ZH_PLACES_OOD if bp[1] == 'zh' else sg.EN_PLACES_OOD,
                                  sg.ZH_ORGS_OOD if bp[1] == 'zh' else sg.EN_ORGS_OOD,
                                  bp[1], source_kind='manual', ood=True)
            out.extend(recs)
    return out

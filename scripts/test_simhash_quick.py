import sys, time
sys.path.insert(0, r'K:\SXPL4D\scripts')
import py_compile
py_compile.compile(r'K:\SXPL4D\scripts\fast_etl.py', doraise=True)
import fast_etl as fe

s1 = ('北京大学创立于1898年，初名京师大学堂，是中国近代第一所国立综合性大学。辛亥革命后更名为北京大学校，严复出任首任校长。'
      '1917年蔡元培出任校长，倡导思想自由兼容并包，推动新文化运动发展。五四运动期间，北大师生发挥了先锋作用。'
      '抗战时期与清华大学、南开大学共同组建西南联合大学，在艰苦环境中坚持办学。1952年院系调整后迁至燕园旧址。')
s2 = '全球气候变化报告指出，极端天气事件频率在过去三十年显著上升，各国需要加强碳排放治理、可再生能源投资与气候适应能力建设。'
s3 = 'The stock market index closed higher on Monday amid strong technology earnings, lower bond yields, and renewed investor optimism across global markets.'
s_ins = s1[:60] + '近年来学校在人工智能与交叉学科领域持续加大科研投入。' + s1[60:]

h1, h2, h3, h_ins = map(fe.simhash64_fast, (s1, s2, s3, s_ins))
print('bit counts:', h1.bit_count(), h2.bit_count(), h3.bit_count())
d12, d13, di = (h1 ^ h2).bit_count(), (h1 ^ h3).bit_count(), (h1 ^ h_ins).bit_count()
print('hamming: s1-s2=', d12, 's1-s3=', d13, 's1-ins=', di)
assert d12 >= 20 and d13 >= 20 and di <= 15

t0 = time.time()
for _ in range(10000):
    fe.simhash64_fast(s1)
print('simhash ms/call =', round((time.time() - t0) * 1000 / 10000, 4))

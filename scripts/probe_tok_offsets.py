# -*- coding: utf-8 -*-
import sys, json
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
from tokenizers import Tokenizer
tok = Tokenizer.from_file(r'K:\SXPL4D\tokenizer\tokenizer.json')
s = "<u>你好世界 Paris <sep> 测试<a><ans>答案<end>"
enc = tok.encode(s)
print("ids len:", len(enc.ids))
for i, (tid, off) in enumerate(zip(enc.ids, enc.offsets)):
    ch_slice = s[off[0]:off[1]]
    b_slice = s.encode('utf-8')[off[0]:off[1]].decode('utf-8', errors='replace')
    print(i, repr(tok.id_to_token(tid)), off, "char_slice=", repr(ch_slice), "byte_slice=", repr(b_slice))

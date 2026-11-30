# extract-gguf-template.py GGUF OUT: write a GGUF file's tokenizer.chat_template to OUT (pip install gguf).
import sys, gguf
r = gguf.GGUFReader(sys.argv[1])
f = r.fields["tokenizer.chat_template"]
open(sys.argv[2], "w").write(bytes(f.parts[f.data[0]]).decode("utf-8"))
print("wrote", sys.argv[2])

# =====================================================================
# MYGPT : GPT ko scratch se banana (Karpathy ke "Let's build GPT" video se)
# Dataset: Tiny Shakespeare (character-level)
#
# File ka plan:
#   1. Settings (hyperparameters)
#   2. Data load karna + tokenizer (text <-> numbers)
#   3. Train / validation split
#   4. Batches banana (get_batch)
#   5. Model (Bigram + position embedding)
#   6. Training loop + loss napna
#   7. Self-attention ke experiments (xbow, key, query, value)
# =====================================================================

import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------------
# 1. Settings (hyperparameters) : ek hi jagah, yahin se badlo
# ---------------------------------------------------------------------
batch_size = 32      # ek saath kitne alag-alag tukde (sequences) train karne hain
block_size = 32       # context length: model max kitne pichhle characters dekh sakta hai
max_iters = 3000      # training ke kitne steps
learning_rate = 1e-3  # model ke numbers ek step mein kitna badlein
device = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU ho toh GPU, warna CPU
eval_iters = 200      # loss napne ke liye kitne batches ka average lena hai
n_embd = 64            # har character ke liye kitne numbers (embedding size)
n_head = 4             # attention ke kitne heads (n_embd / n_head = har head ka size)
n_layer = 3            # kitne transformer blocks ek ke upar ek
dropout = 0.2         # training mein 20% numbers randomly 0 kar do (ratta maarne se rokta hai)
# ---------------------------------------------------------------------
# 2. Data load karna
# ---------------------------------------------------------------------
# input.txt mein poora Shakespeare text hai
with open('input.txt' , 'r' , encoding='utf-8') as f:
    txt = f.read()

# ---------------------------------------------------------------------
# Vocabulary + Tokenizer
# ---------------------------------------------------------------------
# text mein jitne unique characters hain unko sorted list mein rakho
# sorted isliye: set ka koi order nahi hota, sort karne se mapping har baar same rehti hai
chars = sorted(list(set(txt)))
vocab_size = len(chars)   # 65

# mapping: character <-> number
stoi = {ch : i for i,ch in enumerate(chars)}   # string to integer  ('a' -> 39)
itos = { i : ch for i,ch in enumerate(chars)}  # integer to string  (39 -> 'a')
encode = lambda s: [stoi[c] for c in s]        # text -> numbers ki list
decode = lambda l: ''.join([itos[i] for i in l])   # numbers ki list -> text

# poore text ko numbers mein badalkar ek PyTorch tensor banao
data = torch.tensor(encode(txt) , dtype=torch.long)   # long = integers (embedding ko yahi chahiye)

# ---------------------------------------------------------------------
# 3. Train aur validation split
# ---------------------------------------------------------------------
# pehla 90% train (model isse seekhta hai), baaki 10% validation (model ne ye nahi dekha)
# shuffle nahi kiya, kyunki text ka order (kahani) bigadna nahi hai
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]


train_data[:block_size+1]

# ---------------------------------------------------------------------
# x aur y ka idea (sirf samajhne ke liye, model ise use nahi karta)
# ---------------------------------------------------------------------
# x = input (8 characters), y = target (x ek position aage)
# y ka har number x ke us number ka "agla character" hai
x = train_data[:block_size]
y = train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]     # ab tak jo dikha (1 character, phir 2, ... phir 8)
    target = y[t]         # agla character jo batana hai


# ---------------------------------------------------------------------
# 4. Batches banana
# ---------------------------------------------------------------------
torch.manual_seed(1337)   # har run mein same random numbers aayein

def get_batch(split):
    # split 'train' ho ya 'val', us hisaab se data chuno
    data = train_data if split == 'train' else val_data
    # batch_size random jagahen chuno jahan se tukde kaatne hain
    ix = torch.randint(len(data) - block_size , (batch_size,))
    # x: block_size characters ke tukde, ek ke upar ek (stack)
    x = torch.stack([data[i:i + block_size] for i in ix])
    # y: wahi tukde ek position aage (target = agla character)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)   # GPU par bhejo (CPU par kuch nahi badalta)
    return x, y   # dono ka shape (batch_size, block_size)

xb , yb = get_batch('train')
# ---------------------------------------------------------------------
# 5. Model
# ---------------------------------------------------------------------
class Head(nn.Module):
    """ Self-attention ka ek head: key, query, value """

    def __init__(self, head_size):
        super().__init__()
        self.key  = nn.Linear(n_embd , head_size , bias=False)     # pehchaan
        self.query  = nn.Linear(n_embd , head_size , bias=False)   # sawal
        self.value  = nn.Linear(n_embd , head_size , bias=False)   # jaankari
        # tril fix hai (seekhta nahi), isliye register_buffer
        self.register_buffer('tril' , torch.tril(torch.ones(block_size , block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)
        # sawal x pehchaan = match ka score. (B,T,hs) @ (B,hs,T) -> (B,T,T)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5   # **-0.5: scores ko bahut bade hone se rokta hai
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # peeche walon ko mat dekho
        wei = F.softmax(wei, dim=-1)    # scores -> hissa (row ka sum 1)
        wei = self.dropout(wei)         # dhyan ke kuch hisse randomly band
        v = self.value(x)    # (B, T, head_size)
        out = wei @ v        # (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
      def __init__(self, num_heads, head_size):
          super().__init__()
          self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
          self.proj = nn.Linear(n_embd , n_embd)
          self.dropout = nn.Dropout(dropout)
      def forward(self , x): 
          out = torch.cat([h(x) for h in self.heads] , dim=-1)
          out = self.dropout(self.proj(out))
          return out

class FeedForward(nn.Module):

    def __init__(self,n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd),nn.ReLU() , nn.Linear( 4 * n_embd,n_embd) , nn.Dropout(dropout))

    def forward(self , x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: pehle characters baat karte hain (attention), phir akele sochte hain (feed-forward) """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head                      # jaise 384 // 6 = 64
        self.sa = MultiHeadAttention(n_head, head_size)   # baat-cheet (communication)
        self.ffwd = FeedForward(n_embd)                   # akele sochna (computation)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # residual: purana x + attention ka jawab (pehle LayerNorm)
        x = x + self.ffwd(self.ln2(x))   # residual: purana x + feed-forward ka jawab (pehle LayerNorm)
        return x


class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # har character ke liye n_embd numbers ki ek row (lookup table)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # har jagah (0 se block_size-1) ke liye bhi ek row: model ko pata chale kaun kahan hai
        self.position_embedding_table = nn.Embedding(block_size,n_embd)
        # n_layer blocks ek ke baad ek, aakhir mein final LayerNorm
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)], nn.LayerNorm(n_embd))
        # n_embd numbers ko vocab_size (65) scores mein badalta hai
        self.lm_head = nn.Linear(n_embd,vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape   # B = batch, T = kitne characters (time)

        tok_emb = self.token_embedding_table(idx)                                # (B, T, n_embd) character ki jaankari
        pos_emb = self.position_embedding_table(torch.arange(T,device=device))   # (T, n_embd) jagah ki jaankari
        x = tok_emb + pos_emb                                                    # dono mila diye
        x = self.blocks(x)      # n_layer transformer blocks (attention + feed-forward)
        logits = self.lm_head(x)                                                 # (B, T, vocab_size) agle character ke scores

        # --- loss ---
        # targets nahi diye (generate ke time) toh loss nahi nikalte
        if targets is None:
            loss = None
        else:
            B , T , C = logits.shape
            # cross_entropy ko (B*T, C) shape chahiye, isliye reshape
            logits = logits.view(B*T , C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits , targets)   # model ka guess kitna galat hai

        return logits , loss

    # --- generation: model se naya text banwana ---
    def generate(self , idx , max_new_tokens):
        # idx: (B, T) abhi tak ka text (numbers mein)
        for _ in range (max_new_tokens):
            # sirf aakhri block_size characters do, warna position table se bahar jaayega
            idx_cond = idx[:, -block_size:]
            logits , loss = self(idx_cond)                     # scores nikalo
            logits = logits[:,-1,:]                            # sirf aakhri position ke scores (B, C)
            probs = F.softmax(logits , dim=-1)                 # scores -> probabilities
            idx_next = torch.multinomial(probs,num_samples=1)  # probability ke hisaab se ek character chuno
            idx = torch.cat((idx,idx_next),dim=1)              # chuna hua character text ke aage jod do
        return idx

m = BigramLanguageModel().to(device)   # model ko GPU/CPU par bhejo
logits, loss = m(xb, yb)

# ---------------------------------------------------------------------
# 6. Training
# ---------------------------------------------------------------------
# optimizer model ke numbers ko thoda thoda badalta hai taaki loss kam ho
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)


# estimate_loss: ek batch ka loss upar-neeche hota hai, isliye eval_iters batches ka average lete hain
@torch.no_grad()   # yahan sirf napna hai, seekhna nahi, isliye gradient nahi chahiye
def estimate_loss():
    out = {}
    m.eval()   # model ko test mode mein daalo
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()  # wapas training mode
    return out

for steps in range(max_iters):
    # har 500 steps par train aur val loss print karo
    if steps % 500 == 0:
        losses = estimate_loss()
        print(f"step {steps}: train {losses['train']:.4f}, val {losses['val']:.4f}")

    xb, yb = get_batch('train')                 # naya batch lo
    logits, loss = m(xb, yb)                    # model chalao, loss nikalo
    optimizer.zero_grad(set_to_none=True)       # purane gradients saaf karo
    loss.backward()                             # har number ke liye gradient nikalo
    optimizer.step()                            # numbers ko thoda badlo

print("loss after training:", loss.item())   # aakhri batch ka loss

# text generate karo: character 0 (newline) se shuru, 500 naye characters
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(idx, max_new_tokens=500)[0].tolist()))

# ---------------------------------------------------------------------
# 7. Self-attention ke experiments (model ke andar abhi nahi lage)
# ---------------------------------------------------------------------

# --- Tareeka 1: xbow, for loop se ---
# har position par: us position tak ke saare positions ka average (peeche walon ko mat dekho)
torch.manual_seed(1337)
B, T, C = 4, 8, 2          # 4 classes, har class mein 8 bachche, har bachche ke 2 numbers
x = torch.randn(B, T, C)

xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1]                  # (t+1, C) is position tak ke sab
        xbow[b, t] = torch.mean(xprev, 0)   # unka average


# --- Tareeka 2: wahi kaam softmax + matrix multiplication se (tez) ---
tril = torch.tril(torch.ones(T, T))                # neeche ka triangle: kaun kisko dekh sakta hai
wei = torch.zeros((T, T))                          # abhi sab barabar important
wei = wei.masked_fill(tril == 0, float('-inf'))    # aage wale positions ko -inf (dekhna mana)
wei = F.softmax(wei, dim=-1)                       # -inf -> 0, baaki barabar hissa (row ka sum = 1)
xbow3 = wei @ x                                    # xbow jaisa hi answer, par ek line mein

# --- Self-attention: wei ko barabar rakhne ki jagah model se seekhwao ---
torch.manual_seed(1337)
B, T, C = 4, 8, 32
x = torch.randn(B, T, C)

head_size = 16
key = nn.Linear(C, head_size, bias=False)     # "mere paas kya hai" (pehchaan)
query = nn.Linear(C, head_size, bias=False)   # "mujhe kya chahiye" (sawal)
k = key(x)    # (B, T, 16)
q = query(x)  # (B, T, 16)

# sawal x pehchaan = match ka score. (B,T,16) @ (B,16,T) -> (B,T,T)
wei = q @ k.transpose(-2, -1)

# mask + softmax : peeche walon ko mat dekho, phir scores ko hissa banao
tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)    # har row ka sum 1

# value: "agar koi mujh par dhyan de toh main kya jaankari doon"
value = nn.Linear(C, head_size, bias=False)
v = value(x)        # (B, T, 16)
out = wei @ v       # (B, T, T) @ (B, T, 16) -> (B, T, 16)
print(out.shape)
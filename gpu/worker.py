# GPU worker: trains and runs the same window-and-arms creature as brain/brain.js, with its flat
# weight layout and the same Adam step (global-norm clipping, bias correction), so weights move
# between the two without conversion. The JavaScript side stays in charge: it makes the tasks,
# scores answers and decides; this process only trains and answers.
#
# Protocol: one JSON object per line on stdin, one reply per line on stdout.
#   {"op":"init","cfg":{V,n,d,H,A},"weights":"<file of float32>","lr":1e-3,"clip":1.0}
#   {"op":"init","cfg":{"kind":"reader",V,n,D,layers,heads},"seed":1,"lr":3e-4,"clip":1.0,"weights":"<optional saved .pt>"}
#       a reader: a small transformer whose characters attend to every earlier character in the
#       window, with a distance penalty per head (ALiBi) instead of absolute positions, so the
#       same weights read questions of any length. It has no JavaScript counterpart.
#   {"op":"train","windows":"<base64 bytes, B*n>","targets":"<base64 bytes, B>"}  -> {"loss":x}
#   {"op":"answer","prompts":[[ids...],...],"max":200}  -> {"outs":[[ids...],...]}  (greedy, 0 ends)
#   {"op":"save","path":"<file>"}  -> {"ok":true}
#   {"op":"quit"}
import base64, json, sys
import torch

def layout(V, n, d, H, A):
    C = n * d; o = 0; L = {'C': C}
    L['E'] = o; o += V * d
    L['Wg'] = o; o += A * C
    L['bg'] = o; o += A
    L['arm0'] = o; L['per'] = H * C + H + V * H + V
    o += A * L['per']
    L['size'] = o
    return L

class Brain:
    def __init__(self, cfg, flat, lr, clip, device):
        self.cfg = cfg; V, n, d, H, A = (cfg[k] for k in 'VndHA')
        self.L = layout(V, n, d, H, A)
        if flat.numel() != self.L['size']: raise ValueError('weights do not match the shape')
        self.P = flat.to(device=device, dtype=torch.float32).clone().requires_grad_(True)
        self.m = torch.zeros_like(self.P); self.v = torch.zeros_like(self.P); self.t = 0
        self.lr, self.clip, self.device = lr, clip, device

    def logits(self, windows):  # windows: LongTensor [B, n]
        V, n, d, H, A = (self.cfg[k] for k in 'VndHA'); L = self.L; C = L['C']; P = self.P
        E = P[L['E']:L['E'] + V * d].view(V, d)
        Wg = P[L['Wg']:L['Wg'] + A * C].view(A, C); bg = P[L['bg']:L['bg'] + A]
        arms = P[L['arm0']:L['arm0'] + A * L['per']].view(A, L['per'])
        W1 = arms[:, :H * C].reshape(A * H, C); b1 = arms[:, H * C:H * C + H]
        W2 = arms[:, H * C + H:H * C + H + V * H].reshape(A, V, H); b2 = arms[:, H * C + H + V * H:]
        x = E[windows].reshape(windows.shape[0], C)                       # [B, C]
        g = torch.softmax(x @ Wg.T + bg, dim=1)                             # [B, A]
        h = torch.tanh((x @ W1.T).view(-1, A, H) + b1)                      # [B, A, H]
        o = torch.bmm(h.transpose(0, 1), W2.transpose(1, 2)).transpose(0, 1) + b2  # [B, A, V]
        return (g.unsqueeze(2) * o).sum(1)                                  # [B, V]

    def train(self, windows, targets):
        loss = torch.nn.functional.cross_entropy(self.logits(windows), targets)  # gradient p - onehot, as in JS
        self.P.grad = None
        loss.backward()
        with torch.no_grad():
            G = self.P.grad
            G = G * torch.clamp(self.clip / (G.norm() + 1e-30), max=1.0)
            self.t += 1; b1, b2, eps = 0.9, 0.999, 1e-8
            self.m.mul_(b1).add_(G, alpha=1 - b1); self.v.mul_(b2).addcmul_(G, G, value=1 - b2)
            c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
            self.P -= self.lr * ((self.m / c1) / ((self.v / c2).sqrt() + eps))
        return loss.item()

    @torch.no_grad()
    def answer(self, prompts, max_len):
        n = self.cfg['n']; V = self.cfg['V']
        ctx = [list(p) for p in prompts]; outs = [[] for _ in prompts]; live = list(range(len(prompts)))
        for _ in range(max_len):
            if not live: break
            win = torch.tensor([ctx[i][-n:] for i in live], device=self.device, dtype=torch.long)
            best = self.logits(win).argmax(dim=1).tolist()  # greedy; ties go to the lowest id, as in JS
            still = []
            for i, t in zip(live, best):
                if t == 0: continue
                outs[i].append(t); ctx[i].append(t); still.append(i)
            live = still
        return outs

class Reader(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        V, D, Lr, Hd = cfg['V'], cfg['D'], cfg['layers'], cfg['heads']
        self.cfg = cfg; self.heads = Hd
        self.emb = torch.nn.Embedding(V, D)
        self.blocks = torch.nn.ModuleList()
        for _ in range(Lr):
            self.blocks.append(torch.nn.ModuleDict({
                'ln1': torch.nn.LayerNorm(D), 'qkv': torch.nn.Linear(D, 3 * D), 'out': torch.nn.Linear(D, D),
                'ln2': torch.nn.LayerNorm(D), 'up': torch.nn.Linear(D, 4 * D), 'down': torch.nn.Linear(4 * D, D)}))
        self.lnf = torch.nn.LayerNorm(D); self.head = torch.nn.Linear(D, V)
        slopes = torch.tensor([2 ** (-8 * (h + 1) / Hd) for h in range(Hd)])
        n = cfg['n']; dist = torch.arange(n)[None, :] - torch.arange(n)[:, None]  # key minus query
        bias = slopes[:, None, None] * dist[None].clamp(max=0).float()          # nearer keys cost less
        bias = bias.masked_fill(dist[None] > 0, float('-inf'))                    # no looking ahead
        self.register_buffer('bias', bias, persistent=False)

    def forward(self, windows):  # [B, n] -> logits for the character after each window [B, V]
        B, n = windows.shape; x = self.emb(windows); Hd = self.heads; D = x.shape[-1]
        for b in self.blocks:
            q, k, v = b['qkv'](b['ln1'](x)).view(B, n, 3, Hd, D // Hd).permute(2, 0, 3, 1, 4)
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=self.bias[:, :n, :n])
            x = x + b['out'](a.transpose(1, 2).reshape(B, n, D))
            x = x + b['down'](torch.nn.functional.gelu(b['up'](b['ln2'](x))))
        return self.head(self.lnf(x[:, -1]))

class ReaderBrain:
    def __init__(self, cfg, seed, lr, clip, device):
        torch.manual_seed(seed)
        self.cfg = cfg; self.device = device; self.clip = clip
        self.net = Reader(cfg).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
        self.P = torch.nn.utils.parameters_to_vector(self.net.parameters())

    def logits(self, windows): return self.net(windows)

    def train(self, windows, targets):
        loss = torch.nn.functional.cross_entropy(self.net(windows), targets)
        self.opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip); self.opt.step()
        return loss.item()

    answer = Brain.answer

    def save(self, path): torch.save(self.net.state_dict(), path)

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    brain = None
    for line in sys.stdin:
        msg = json.loads(line); op = msg.get('op')
        try:
            if op == 'init' and msg['cfg'].get('kind') == 'reader':
                brain = ReaderBrain(msg['cfg'], int(msg.get('seed', 1)), float(msg.get('lr', 3e-4)), float(msg.get('clip', 1.0)), device)
                if msg.get('weights'): brain.net.load_state_dict(torch.load(msg['weights'], map_location=device, weights_only=True))
                reply = {'ok': True, 'device': device, 'params': sum(p.numel() for p in brain.net.parameters())}
            elif op == 'init':
                cfg = msg['cfg']; flat = torch.from_file(msg['weights'], dtype=torch.float32, size=layout(*(cfg[k] for k in 'VndHA'))['size'])
                brain = Brain(cfg, flat, float(msg.get('lr', 1e-3)), float(msg.get('clip', 1.0)), device)
                reply = {'ok': True, 'device': device, 'params': brain.P.numel()}
            elif op == 'train':
                n = brain.cfg['n']
                w = torch.frombuffer(bytearray(base64.b64decode(msg['windows'])), dtype=torch.uint8).to(device).long().view(-1, n)
                t = torch.frombuffer(bytearray(base64.b64decode(msg['targets'])), dtype=torch.uint8).to(device).long()
                reply = {'loss': brain.train(w, t)}
            elif op == 'answer':
                reply = {'outs': brain.answer(msg['prompts'], int(msg.get('max', 200)))}
            elif op == 'save':
                if isinstance(brain, ReaderBrain): brain.save(msg['path'])
                else: brain.P.detach().cpu().numpy().tofile(msg['path'])
                reply = {'ok': True}
            elif op == 'quit':
                break
            else:
                reply = {'error': f'unknown op {op}'}
        except Exception as e:  # report to the conductor instead of dying silently
            reply = {'error': f'{type(e).__name__}: {e}'}
        sys.stdout.write(json.dumps(reply) + '\n'); sys.stdout.flush()

if __name__ == '__main__':
    main()

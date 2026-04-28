import json
import os
import numpy as np
import librosa
import torch
import torch.nn.functional as F

data_dir = 'path/to/human_choices'
wer_path = 'path/to/listen_test_full.json'
data = {}

save_path = 'human_pref_data.json'

min_time = 10000
think_time = 5000
eps = 1e-5

with open(wer_path, 'r') as f:
    wer_data = json.load(f)
wer_data = {item['TestID']: item for item in wer_data}

def get_path(str):
    return 'path/to/audio.wav'

def get_data(pool):
    ids = []
    for it in pool:
        if not it['id'] in ids:
            ids.append(it['id'])

    ret = {}

    def get_k(l):
        k = []
        for test_id in ids:
            k.append(np.sum(1 for it in pool if test_id == it['id'] and abs(it['label'] - l) < eps))
        return k
    ret['kA'] = get_k(0.0)
    ret['kB'] = get_k(1.0)
    ret['kC'] = get_k(0.5)

    print(f"r = {(np.sum(ret['kC']))/(np.sum(ret['kA']) + np.sum(ret['kB']) + np.sum(ret['kC']))}")
    
    def get_key(key, a_or_b):
        ret = []
        for test_id in ids:
            ret.append(wer_data[test_id]['Metrics'][a_or_b][key])
        return ret
    
    ret['c_A'] = get_key('C', 'A')
    ret['c_B'] = get_key('C', 'B')

    ret['pe_A'] = get_key('ph_errors', 'A')
    ret['pe_B'] = get_key('ph_errors', 'B')

    ret['npe_A'] = get_key('non_ph_errors', 'A')
    ret['npe_B'] = get_key('non_ph_errors', 'B')

    ret['n_A'] = get_key('N', 'A')
    ret['n_B'] = get_key('N', 'B')

    return ret

class AlphaFitter:
    def __init__(self, lr=0.05):
        self.alpha = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.Adam([self.alpha], lr=lr)

    def encode_choice(self, choices):
        """
        choices: list of strings ["A", "B", "can't decide"]
        return tensor y in {0, 0.5, 1}
        """
        y = []
        for c in choices:
            if c == "A":
                y.append(0.0)
            elif c == "B":
                y.append(1.0)
            else:   # can't decide
                y.append(0.5)
        return torch.tensor(y)

    def fit(
        self,
        data,
        steps=2000,
        lambda_tie=0.5,
        verbose=True
    ):
        c_A = torch.tensor(data['c_A'], dtype=torch.float32)
        pe_A = torch.tensor(data['pe_A'], dtype=torch.float32)
        npe_A = torch.tensor(data['npe_A'], dtype=torch.float32)
        n_A = torch.tensor(data['n_A'], dtype=torch.float32)
        
        c_B = torch.tensor(data['c_B'], dtype=torch.float32)
        pe_B = torch.tensor(data['pe_B'], dtype=torch.float32)
        npe_B = torch.tensor(data['npe_B'], dtype=torch.float32)
        n_B = torch.tensor(data['n_B'], dtype=torch.float32)

        # y = self.encode_choice(choices)
        # y = torch.tensor(labels, dtype=torch.float32)
        kA = torch.tensor(data['kA'], dtype=torch.float32)
        kB = torch.tensor(data['kB'], dtype=torch.float32)
        kC = torch.tensor(data['kC'], dtype=torch.float32)

        eps = 1e-8

        total = kA + kB + kC + eps

        for step in range(steps):
            u_B = (c_B - self.alpha * pe_B - npe_B) / n_B
            u_A = (c_A - self.alpha * pe_A - npe_A) / n_A
            delta_U = u_B - u_A

            p = torch.sigmoid(delta_U)

            # -------- preference likelihood --------
            loss_pref = -(kB / total * torch.log(p + eps) +
                        kA / total * torch.log(1 - p + eps))

            # -------- tie constraint --------
            loss_tie = (kC / total) * delta_U.pow(2)

            loss = (loss_pref + lambda_tie * loss_tie).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if verbose and step % 200 == 0:
                print(f"step {step:4d} | loss {loss.item():.4f} | alpha {self.alpha.item():.4f} | delta U {delta_U.mean()}")

        return self.alpha.item()

def get_alpha(data, verbose=False, steps=600, lambda_tie=0.1):

    fitter = AlphaFitter(lr=0.05)
    alpha_star = fitter.fit(
        data,
        steps=steps,
        verbose=verbose,
        lambda_tie=lambda_tie,
    )

    return alpha_star


def main():
    all_pref_label_pool = []
    count = 0

    for filename in os.listdir(data_dir):
        file_path = os.path.join(data_dir, filename)
        with open(file_path, 'r') as f:
            human_data = json.load(f)

        for example in human_data:
            if 'Preference' in example and 'PresentationOrder' in example:

                audio_path = get_path(example["TestID"])
                y, sr = librosa.load(audio_path, sr=None)
                duration = len(y) / sr

                if example["Runtime"] < min_time and example["Runtime"] < duration * 1000 + think_time:
                    continue
                pref_label = None
                if example['PresentationOrder'] == "A=A, B=B":
                    if example['Preference'] == "B":
                        pref_label = 1.0
                    elif example['Preference'] == "A":
                        pref_label = 0.0
                    else:
                        pref_label = 0.5
                elif example['PresentationOrder'] == "A=B, B=A":
                    if example['Preference'] == "B":
                        pref_label = 0.0
                    elif example['Preference'] == "A":
                        pref_label = 1.0
                    else:
                        pref_label = 0.5
                else:
                    raise
                assert pref_label is not None

                all_pref_label_pool.append({
                    'id': example['TestID'],
                    'label': pref_label,
                })
                count += 1

    print(f"All choices count: {count}")

    l = 0.1
    data = get_data(all_pref_label_pool)
    alpha = get_alpha(data, verbose=True, steps=1000, lambda_tie=l)
    print("\nFitted alpha =", alpha)

if __name__ == '__main__':
    main()
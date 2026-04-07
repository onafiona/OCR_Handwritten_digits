# main.py
import math
import random

def one_hot(label, num_classes=10):
    y = [0.0] * num_classes
    y[label] = 1.0
    return y

def derivata(x, func, theta, g, a):
    if func == "sigmoid":
        s = 1.0 / (1.0 + math.exp(-g * (x - theta)))
        return g * s * (1.0 - s)
    elif func == "tanh":
        t = math.tanh(x)
        return 1.0 - t * t
    elif func == "linear":
        return 1.0 if (-a <= x <= a) else 0.0
    else:
        return 0.0


def combinari(inputs, pond, method):
    val = []
    for i in range(len(inputs)):
        val.append(inputs[i] * pond[i])

    if method == 'sum':
        s = 0.0
        for v in val:
            s += v
        return s
    elif method == 'product':
        p = 1.0
        for v in val:
            p *= v
        return p
    elif method == 'min':
        return min(val)
    elif method == 'max':
        return max(val)

def activare(x, func, theta, g, a):
    if func == "step":
        return 0 if x < theta else 1
    elif func == "sign":
        return -1 if x <= theta else 1
    elif func == "sigmoid":
        return 1.0 / (1.0 + math.exp(-g * (x - theta)))
    elif func == "tanh":
        return math.tanh(x)
    elif func == "linear":
        if x < -a: return -1
        if x >  a: return  1
        return x

def strat_neuroni(inputs, ponderi_strat, method, func, theta, g, a):
    iesiri = []
    global_inputs = []

    are_bias = len(ponderi_strat[0]) == len(inputs) + 1
    inputs_eff = inputs + [1.0] if are_bias else inputs

    for j in range(len(ponderi_strat)):
        z = combinari(inputs_eff, ponderi_strat[j], method)
        global_inputs.append(z)
        iesiri.append(activare(z, func, theta, g, a))

    return iesiri, global_inputs

def retea(inputs, structura_retea):
    iesiri_curente = inputs
    iesiri_total = [inputs]
    global_inputs_total = [[]]

    for strat in structura_retea:
        iesiri_curente, global_inputs = strat_neuroni(
            iesiri_curente, strat['ponderi'],
            strat['method'],
            strat['func'],
            strat['theta'],
            strat['g'],
            strat['a']
        )
        iesiri_total.append(iesiri_curente)
        global_inputs_total.append(global_inputs)

    return iesiri_total, global_inputs_total


#BACKWARD PROPAGATION

def sgd_step(x, y_label, structura_retea, lr=0.1, num_classes=10):
    A, Z = retea(x, structura_retea)
    y_true = one_hot(y_label, num_classes)
    L = len(structura_retea)

    out= A[-1]
    func_L= structura_retea[-1]['func']
    theta_L= structura_retea[-1]['theta']
    g_L= structura_retea[-1]['g']
    a_L= structura_retea[-1]['a']

    delta = [0.0] * len(out)
    for j in range(len(out)):
        dact = derivata(Z[-1][j], func_L, theta_L, g_L, a_L)
        delta[j] = (out[j] - y_true[j]) * dact

    for l in range(L - 1, -1, -1):
        strat= structura_retea[l]
        W  = strat['ponderi']
        a_prev= A[l]

        nout = len(W)
        nin  = len(W[0])

        are_bias_cur = (nin == len(a_prev) + 1)
        a_prev_eff = a_prev + [1.0] if are_bias_cur else a_prev

        W_old = [row[:] for row in W]


        if l > 0:
            strat_prev  = structura_retea[l - 1]
            func_prev   = strat_prev['func']
            theta_prev  = strat_prev['theta']
            g_prev      = strat_prev['g']
            a_prev_par  = strat_prev['a']


            n_prev_neurons = len(strat_prev['ponderi'])
            delta_prev = [0.0] * n_prev_neurons

            last_k = n_prev_neurons - 1

            for k in range(n_prev_neurons):
                s = 0.0
                for j in range(nout):
                    s += W_old[j][k] * delta[j]
                dact_prev = derivata(Z[l][k], func_prev, theta_prev, g_prev, a_prev_par)
                delta_prev[k] = s * dact_prev


        for j in range(nout):
            for k in range(nin):

                W[j][k] -= lr * delta[j] * a_prev_eff[k]

        if l > 0:
            delta = delta_prev


def train_sgd(train_x, train_y, structura_retea, epochs=1, lr=0.1):
    n = len(train_y)
    idx = list(range(n))
    for _ in range(epochs):
        random.shuffle(idx)
        for i in idx:
            sgd_step(train_x[i], train_y[i], structura_retea, lr=lr)



def predict_digit(x, structura_retea):
    A, _ = retea(x, structura_retea)
    out = A[-1]
    idx = 0
    val = out[0]
    for i in range(1, len(out)):
        if out[i] > val:
            val = out[i]
            idx = i
    return idx, out

def evaluate_acc(test_x, test_y, structura_retea):
    ok = 0
    for x, y in zip(test_x, test_y):
        p, _ = predict_digit(x, structura_retea)
        if p == y:
            ok += 1
    return ok / len(test_y) if test_y else 0.0

// The same letter can describe different measurements in these two experiments.
(() => {
  "use strict";

  const symbols = window.labSymbols ??= {};
  symbols.sampling = {
    z: ["词元的 logit，即归一化之前的实数分数。下标 i 指定词元。", "A token’s logit, its real-valued score before normalization. Subscript i identifies the token."],
    m: ["所有候选词元中最大的 logit。本例为 3.2。每个分数都减去 m，可以稳定地计算指数。", "The largest candidate logit, 3.2 here. Subtracting it from every score makes exponentiation numerically stable."],
    T: ["正温度。用 T 缩放分数差距，较小的 T 会让权重更偏向最高分词元。", "Positive temperature. It scales logit differences. A smaller T concentrates weight on the highest-scoring tokens."],
    w: ["词元的未归一化权重。分数减去 m、除以 T，再取指数；最高分词元的权重为 1。", "A token’s unnormalized weight. Center its logit at m, scale by T, then exponentiate. The top token has weight 1."],
    q: ["完整 softmax 分布的概率。在应用 top-k 之前，五个词元的 q 值之和为 1。", "Probability under the full softmax distribution. The five q values sum to 1 before top-k filtering."],
    p: ["实际用来采样的概率。保留词元重新归一化，被 top-k 排除的词元概率为 0。", "Probability used for drawing a token. Retained tokens are renormalized and excluded tokens receive probability zero."],
    r: ["实测频率，即这一词元的抽中次数占总抽样次数的比例，对应图中的橙点。", "Observed frequency, the share of all draws that returned this token. It sets the orange dot on the chart."],
    c: ["同一参数配置下，该词元被抽中的次数。更改温度或 top-k 会重新计数。", "The number of draws that returned this token with the current settings. Changing temperature or top-k resets the count."],
    N: ["当前分布的抽样总次数。当 N 等于 0 时还无法计算实测频率。", "Total number of draws from the current distribution. Observed frequency is undefined when N is zero."],
    S: ["保留下来的候选词元集合。下标 k 指明保留分数最高的多少个词元。", "The set of retained candidate tokens. Its subscript k gives the number of highest-scoring tokens kept."],
    k: ["按 logit 从高到低保留的词元数，范围为 1 到 5。", "Number of tokens kept in descending logit order, from 1 to 5."],
    i: ["当前正在计算权重、概率或频率的词元编号。", "Index of the token whose weight, probability, or observed frequency is being calculated."],
    j: ["求和时遍历候选词元的下标。写有 j ∈ Sₖ 时只遍历保留的词元。", "Index that runs over tokens in a sum. The restriction j ∈ Sₖ limits the sum to the retained tokens."],
    softmax: ["这里将五个候选词元的温度缩放分数转换成完整的概率分布 q，再进行 top-k 筛选。", "Here softmax turns the five temperature-scaled logits into the full probability distribution q before top-k filtering."],
    "w_j": ["求和中第 j 个候选词元的未归一化权重。把相应候选词元的权重加在一起，得到归一化分母。", "Unnormalized weight of candidate j in the sum. Adding the weights of the relevant candidates gives the denominator."],
    "q_j": ["求和中第 j 个保留词元原有的 softmax 概率。对保留词元求和得到 top-k 筛选留下的总概率。", "Original softmax probability of retained token j. Adding these probabilities gives the mass retained by top-k."],
    "w₂": ["「外套」的未归一化权重。它比最高分低 0.7；温度越低，这个权重越小。", "The unnormalized weight of “coat.” Its score is 0.7 below the highest logit, so lowering the temperature reduces its weight."],
    "p₁": ["按当前温度与 top-k 计算出抽中「雨伞」的理论概率。该词元分数最高，始终保留。", "The theoretical chance of drawing “umbrella” at the current temperature and top-k. As the top-scoring token, it is always retained."],
    "r₁": ["在本次抽样中，「雨伞」的实际出现次数占总抽样次数的比例。", "The observed share of draws that returned “umbrella” in the current run."],
  };

  symbols.tokenizer = {
    B: ["待编码原文的 UTF-8 字节总数，包括文档边界标记的原文字节。", "Total UTF-8 byte count of the input text, including the literal bytes of any document-boundary marker."],
    N: ["按当前 BPE 词表和合并规则编码后得到的词元总数，文档边界标记计为一个词元。", "Number of output tokens after applying the current BPE merges. A document-boundary marker counts as one token."],
    "ρ": ["压缩比，读作 rho。在此按原文 UTF-8 字节数除以 BPE 词元数计算，单位为字节每词元。", "Rho, the compression ratio measured here as original UTF-8 bytes per output BPE token."],
    a: ["候选相邻词元对的左词元。它可以是一个原始字节，也可以是之前的合并项。", "Left token of a candidate adjacent pair. It can be an original byte or a token formed by earlier merges."],
    b: ["候选相邻词元对的右词元，必须紧跟在 a 后面且位于同一片段内。", "Right token of the candidate pair. It must immediately follow a within the same pre-tokenized chunk."],
    u: ["语料中一种不同的预切分片段。求和时每种片段遍历一次，并计入它的出现频率。", "One distinct pre-tokenized chunk in the corpus. The sum visits each distinct chunk once and weights it by frequency."],
    f: ["片段 u 在整个训练语料中的出现次数。每次出现都会贡献该片段中的相邻词元对。", "Frequency of chunk u in the training corpus. Each occurrence contributes that chunk’s adjacent pairs."],
    c: ["一份片段 u 内，相邻词元对 (a,b) 的匹配次数，逐位置扫描时允许窗口重叠。", "Number of adjacent (a,b) matches in one occurrence of chunk u, counting overlapping windows."],
    C: ["词元对 (a,b) 的全语料计数。将每种片段的配对次数乘以片段频率，再求和。", "Corpus-wide count of pair (a,b). Multiply each chunk’s pair count by its frequency, then sum across chunks."],
  };

  // Match both a complete native MathML subscript and its Unicode spelling in prose.
  for (const [term, base] of Object.entries({
    "z_i":"z", "w_i":"w", "q_i":"q", "p_i":"p", "r_i":"r", "c_i":"c", "S_k":"S",
    "w_2":"w₂", "p_1":"p₁", "r_1":"r₁",
    "zᵢ":"z", "wᵢ":"w", "qᵢ":"q", "pᵢ":"p", "rᵢ":"r", "cᵢ":"c", "Sₖ":"S"
  })) {
    symbols.sampling[term] = symbols.sampling[base];
  }
  for (const [term, base] of Object.entries({ "f_u":"f", "c_u":"c", "fᵤ":"f", "cᵤ":"c", "cᵤ(a,b)":"c", "C(a,b)":"C" })) {
    symbols.tokenizer[term] = symbols.tokenizer[base];
  }
})();

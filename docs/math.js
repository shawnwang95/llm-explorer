// Construct native MathML. Leaf arguments are plain text, compound arguments
// are MathML fragments so fractions, indices and roots keep their structure.
(() => {
  const escape = value => String(value).replace(/[&<>]/g, ch => ({'&':'&amp;', '<':'&lt;', '>':'&gt;'}[ch]));
  const row = (...parts) => '<mrow>' + parts.join('') + '</mrow>';
  const leaf = tag => value => '<' + tag + '>' + escape(value) + '</' + tag + '>';
  const math = (content, block) => '<math xmlns="http://www.w3.org/1998/Math/MathML" display="' +
    (block ? 'block' : 'inline') + '">' + content + '</math>';
  window.labMath = {
    display: content => math(content, true),
    inline: content => math(content, false),
    i: leaf('mi'), n: leaf('mn'), o: leaf('mo'), text: leaf('mtext'), row,
    f: (num, den) => '<mfrac>' + row(num) + row(den) + '</mfrac>',
    sub: (base, index) => '<msub>' + row(base) + row(index) + '</msub>',
    sup: (base, power) => '<msup>' + row(base) + row(power) + '</msup>',
    root: content => '<msqrt>' + content + '</msqrt>'
  };
})();

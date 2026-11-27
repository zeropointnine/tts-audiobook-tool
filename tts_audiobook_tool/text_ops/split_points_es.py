"""
Spanish split-point rules; see split_point_rules.py.

Spanish specifics:
- Inverted ¿ and ¡ open a question or exclamation, so a split right before
  them is natural even mid-sentence ("…aquel trabajo | ¿te acuerdas…").
- Accents tell function words apart: "el" (the) binds, "él" (he, him) often
  ends a phrase ("para él"); "tu" (your) binds, "tú" (you) doesn't count.
  Accented interrogatives (qué, cómo...) open indirect questions.
- Unstressed object pronouns (me, te, se, lo, le...) come right before their
  verb ("se lo dije"), and haber is the compound-tense auxiliary ("he
  comido"), so a split after either is awkward.
- "que" introduces most subordinate clauses but also follows verbs it belongs
  with ("tengo que ir"), so it's a phrase starter rather than a clause starter.
  "de" and "a" are left out of the phrase starters ("un poco | de pan",
  "voy | a comer").
"""

from tts_audiobook_tool.text_ops.split_point_rules import SplitPointRules, words

RULES = SplitPointRules(
    clause_starters=words("""
        y e o u ni pero sino
        porque aunque mientras cuando donde adonde si pues
        quien quienes cuyo cuya cuyos cuyas
        qué quién quiénes cuál cuáles cómo dónde cuándo
    """),
    phrase_starters=words("""
        el la los las un una unos unas al
        este esta estos estas ese esa esos esas aquel aquella aquellos aquellas
        mi mis tu tus su sus nuestro nuestra nuestros nuestras
        vuestro vuestra vuestros vuestras cada
        ante bajo con contra desde durante en entre hacia hasta mediante para
        por según sin sobre tras
        que como
    """),
    binding_words=words("""
        el la los las un una unos unas al del lo
        este esta estos estas ese esa esos esas aquel aquella aquellos aquellas
        mi mis tu tus su sus nuestro nuestra nuestros nuestras
        vuestro vuestra vuestros vuestras cada
        algún alguna algunos algunas ningún ninguna otro otra otros otras
        a ante bajo con contra de desde durante en entre hacia hasta mediante
        para por según sin sobre tras
        me te se nos os le les
        he has ha hemos habéis han había habías habíamos habíais habían
        hubo habrá habría habrían haya
        es son era eran fue fueron será sería soy eres somos
        está están estaba estaban estoy estamos estará
        puede pueden podía podían podría podrían
        debe deben debía debería deberían suele suelen
        que como yo no muy tan más
    """),
    clause_marks="¿¡",
)

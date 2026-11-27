"""English split-point rules; see split_point_rules.py."""

from tts_audiobook_tool.text_ops.split_point_rules import SplitPointRules, words

RULES = SplitPointRules(
    clause_starters=words("""
        and but or nor yet
        because while although though whereas
        when whenever where wherever if unless until till since whether once
        which who whom whose
    """),
    # "of" is left out ("a bit | of a workout")
    phrase_starters=words("""
        the a an this these those my your his her its our their
        in on at with from into onto through throughout without within about
        over under between among during for after before across against along
        around behind beyond toward towards upon to
    """),
    # "that" binds as a determiner or a conjunction, but isn't a clause
    # starter, since "that dog" is common. "you" and "it" are often objects.
    binding_words=words("""
        the a an this that these those my your his her its our their
        some any every each no
        of to in on at with from into onto through without within about over
        under between among during for by across against along around behind
        beyond toward towards upon
        am is are was were be been being have has had do does did
        will would can could shall should may might must
        don't doesn't didn't can't won't isn't aren't wasn't weren't
        couldn't wouldn't shouldn't haven't hasn't hadn't
        i'm you're we're they're he's she's it's that's there's
        i've you've we've they've i'll you'll we'll they'll i'd you'd we'd they'd
        i he she we they
        not very so too quite
    """),
)

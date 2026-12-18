from experiments.extension_quality import diff


def test_score_and_tokens_are_distinct():
    def run(tokens,correct):
        return dict(inputs='same',adapter=None,score=int(correct),
                    answers=[dict(question='q',gold='2',tokens=tokens,correct=correct)])
    ref=run([2,3,4],True)
    r=diff(ref,run([2,3],True))
    assert r['changed'][0]['first']==2 and r['losses']==0
    assert diff(ref,run([1],False))['losses']==1

"""GetBY self-test: python selftest.py  -> runs /grade, /spellcheck and the /getby pipeline on built-in samples."""
import sys, os, json, tempfile, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import utf8_stdout
utf8_stdout()

AI = ("The integration of technology in education represents a pivotal shift in how students learn. Moreover, it is "
      "important to note that digital tools not only enhance engagement but also foster deeper understanding, "
      "highlighting their transformative potential. Additionally, educators must navigate the complex landscape of "
      "implementation, ensuring that every student benefits.\n\nIn conclusion, technology serves as a testament to "
      "innovation in learning. By leveraging these tools, institutions can create a more inclusive, effective, and "
      "engaging educational experience for all learners.")
HUMAN = ("We ran the survey in two waves, March and October, because the first batch of responses came back "
         "lopsided: almost 70 percent were from juniors. The second wave fixed that. Response rates were lower in "
         "October (31 percent against 44), which we expected given midterms.\n\nI am still not sure the wording "
         "of question 6 worked. Several students wrote in the margin that they didn't know whether 'advisor' meant "
         "their faculty advisor or the peer mentor; we coded those answers separately and report both.")
SPELL = "Recieving the the data, we could of finished sooner then planned. Its a large affect on an university."


def run(args):
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True, encoding='utf-8', cwd=HERE)
    if p.returncode != 0:
        raise SystemExit(f'FAILED: {args}\n{p.stderr[-2000:]}')
    return json.loads(p.stdout[p.stdout.index('{'):])


def main():
    tmp = tempfile.mkdtemp(prefix='getby_selftest_')
    ok = True
    try:
        for name, text in (('ai', AI), ('human', HUMAN), ('spell', SPELL)):
            with open(os.path.join(tmp, name + '.txt'), 'w', encoding='utf-8') as f:
                f.write(text)
        ai = run(['grade.py', '--text-file', os.path.join(tmp, 'ai.txt'), '--out', tmp, '--name', 'ai'])
        hu = run(['grade.py', '--text-file', os.path.join(tmp, 'human.txt'), '--json-only'])
        print(f"grade: AI sample {ai['ai_probability']}%  human sample {hu['ai_probability']}%")
        if not (ai['ai_probability'] >= 70 and hu['ai_probability'] <= 35):
            ok = False; print('  !! grade separation weaker than expected')
        sp = run(['spellcheck.py', '--text-file', os.path.join(tmp, 'spell.txt'), '--out', tmp, '--name', 'spell'])
        print(f"spellcheck: {sp['total']} issues ({sp['spelling']} spelling, {sp['grammar']} grammar)")
        if sp['total'] < 6:
            ok = False; print('  !! spellcheck found fewer issues than planted (7)')
        pr = run(['getby.py', 'prepare', '--text-file', os.path.join(tmp, 'ai.txt'), '--name', 'selftest', '--out', tmp])
        ids = [p['id'] for p in pr['paragraphs']]
        rw = {str(i): p['text'].replace('Moreover, it is important to note that', 'And').replace('pivotal', 'real')
              for i, p in zip(ids, pr['paragraphs'])}
        rp = os.path.join(pr['workdir'], 'rewrite.json')
        with open(rp, 'w', encoding='utf-8') as f:
            json.dump(rw, f)
        fin = run(['getby.py', 'finalize', pr['workdir'], rp])
        assert os.path.exists(fin['changes_doc']) and os.path.exists(fin['clean_doc'])
        print(f"getby: pipeline OK (before {fin['before']}% -> after {fin['after']}% with a token edit)")
        shutil.rmtree(pr['workdir'], ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('SELFTEST', 'PASSED' if ok else 'COMPLETED WITH WARNINGS')


if __name__ == '__main__':
    main()

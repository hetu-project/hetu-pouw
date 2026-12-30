import sys
g=sys.argv[1]
def ed(f,*rs):
    s=open(f).read()
    for a,b in rs:
        assert s.count(a)==1,(f,s.count(a),a); s=s.replace(a,b)
    open(f,'w').write(s)
ed(g+'/constraint/bn254/solver.go',('func (s *solver) run() error {\n','func (s *solver) run() error {\n\tif p := s.plan(); p != nil {\n\t\treturn s.runPlan(p)\n\t}\n'))
ed(g+'/backend/accelerated/icicle/groth16/bn254/icicle.go',
('''	proveMu.Lock()
	defer proveMu.Unlock()
''','''	// Hetu 补丁: 求解只用 CPU, 不占锁; 其中的承诺 MSM 和求解之后的全部显卡运算各自加锁
'''),
('''		ckBasisMsmDone := make(chan struct{})
''','''		proveMu.Lock()
		defer proveMu.Unlock()
		ckBasisMsmDone := make(chan struct{})
'''),
('''	solution := _solution.(*cs.R1CSSolution)
''','''	proveMu.Lock()
	defer proveMu.Unlock()
	solution := _solution.(*cs.R1CSSolution)
'''))

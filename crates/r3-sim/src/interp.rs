//! Runs the scripts: statements, expressions and the waiting that cutscene
//! scripts do. What the named functions, procedures and conditions do is in
//! [`crate::builtins`].
//!
//! A mind runs its reflex and its rule every tick, each from the top. A
//! behaviour has several scripts, which all run, one after the other. A script
//! can stop at a *meta action* (`TIME_FrozenWait`, `ACTION_WaitEndOfAnim`);
//! the next tick it goes on from there, which is why a stopped script keeps
//! the path of node indices that leads to the statement it stopped at.

use std::sync::Arc;

use r3_data::level::ai::{Ai, NodeKind, Tree};
use r3_data::level::memory::Ptr;

use crate::value::{arithmetic, Value};
use crate::world::{ActorId, World};

/// What a stopped script waits for.
#[derive(Debug, Clone)]
pub(crate) enum WaitKind {
    /// Until the clock reaches this many milliseconds.
    Until(u32),
    /// Until the character's animation ends.
    ActionEnd,
}

/// Where a script stopped: the indices of the nodes from the statement list's
/// top down to the meta action (through the blocks and macros it is in).
#[derive(Debug, Clone)]
pub struct Wait {
    pub(crate) path: Vec<u32>,
    pub(crate) kind: WaitKind,
}

pub(crate) enum Flow {
    Done,
    /// `Break`: leaves the loop, or the script.
    Break,
    Suspend(Wait),
    /// The behaviour that runs was changed (`ChangeMyComport` in a rule,
    /// `ChangeMyComportReflex` in a reflex): nothing more of it runs this
    /// tick. Rayman's running rule sets the stopping animation when the
    /// stick is let go and goes on to a rule that waits for it to end;
    /// its scripts after that would put the running animation straight
    /// back, and macros that change the rule in a branch change it to
    /// another after the branch. Changing the other one goes on: Rayman's
    /// first rule sets his reflex halfway through what it sets up.
    End,
}

/// Whose a script's words are. `scope` is the character the script belongs to:
/// its variables and its `Me`. `me` is the one that functions, procedures and
/// conditions act on, which is somebody else inside `perso.(...)`. The arguments
/// of a call are always evaluated in the scope.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cx {
    pub me: ActorId,
    pub scope: ActorId,
}

impl Cx {
    pub fn of(a: ActorId) -> Cx {
        Cx { me: a, scope: a }
    }
}

const MAX_MACRO_DEPTH: usize = 24;

/// A node kind's name, for what is not simulated.
fn kind_name(kind: NodeKind) -> &'static str {
    match kind {
        NodeKind::Button => "Button",
        NodeKind::Module => "Module",
        NodeKind::ConstantVector => "ConstantVector",
        NodeKind::BeginMacro | NodeKind::EndMacro | NodeKind::EndTree => "macro delimiter",
        NodeKind::KeyWord => "KeyWord",
        NodeKind::Procedure => "Procedure",
        NodeKind::Condition => "Condition",
        NodeKind::MetaAction => "MetaAction",
        _ => "other",
    }
}

fn is_keyword(t: &Tree, name: &str) -> bool {
    t.node.kind == NodeKind::KeyWord && t.node.name() == Some(name)
}

impl World {
    /// Every script of a behaviour as trees, made once.
    fn program(&mut self, ai: &Ai, behavior: Ptr) -> Option<Arc<Vec<Vec<Tree>>>> {
        if let Some(p) = self.behaviours.get(&behavior) {
            return Some(p.clone());
        }
        let b = ai.behavior(behavior)?;
        let program: Vec<Vec<Tree>> = b
            .scripts
            .iter()
            .map(|s| {
                s.trees().unwrap_or_else(|e| {
                    log::warn!("a broken script in {behavior}: {e}");
                    Vec::new()
                })
            })
            .collect();
        let program = Arc::new(program);
        self.behaviours.insert(behavior, program.clone());
        Some(program)
    }

    fn macro_program(&mut self, ai: &Ai, at: Ptr) -> Option<Arc<Vec<Tree>>> {
        if let Some(p) = self.macros.get(&at) {
            return Some(p.clone());
        }
        let m = ai.macro_at(at)?;
        let trees = Arc::new(m.script.trees().unwrap_or_default());
        self.macros.insert(at, trees.clone());
        Some(trees)
    }

    /// One tick of a character's mind: the reflex, then the rule.
    ///
    /// Matches `Rayman3.exe` (`0x4df3a0..0x4df4df`): when a behaviour switches
    /// itself via `ChangeMyComport` / `ChangeMyComportReflex` /
    /// `ChangeMyComportAndMyReflex` without `SetActionReturn(1)`, execution
    /// immediately chains into the newly active behaviour on the same tick.
    /// Calling `SetActionReturn(1)` yields until the next tick.
    pub(crate) fn run_mind(&mut self, ai: &Ai, a: ActorId) {
        const MAX_CHAINS: usize = 8;
        self.search = Default::default();
        if let Some(mind) = self.actors[a].mind.as_mut() {
            mind.turns = mind.turns.wrapping_add(1);
            self.turn = mind.turns as u8;
        }
        for reflex in [true, false] {
            if !reflex && self.actors[a].mind.as_ref().is_some_and(|m| m.reflex_wait.is_some()) {
                // While the reflex is actively frozen in a meta-action (such as
                // `NIK_mSpoAutomaticDoor`'s `REFLEX[2]` `TIME_FrozenWait(1000)` before
                // `KillPerso(Me)`), pause the main rule so it cannot overwrite the
                // reflex and abort the wait/kill (e.g. re-opening `Tower_10`'s arena gate).
                break;
            }
            for _chain in 0..MAX_CHAINS {
                let Some(mind) = self.actors[a].mind.as_ref() else { return };
                let Some(b) = (if reflex { mind.reflex } else { mind.rule }) else { break };
                let switches = mind.switches;
                let changes_before = mind.changes[reflex as usize];
                let Some(program) = self.program(ai, b) else { break };
                self.actors[a].action_return = 0;
                let mind = self.actors[a].mind.as_mut().unwrap();
                let pending = if reflex { mind.reflex_wait.take() } else { mind.rule_wait.take() };
                let (start_idx, mut resume_wait) = match pending {
                    Some((idx, w)) if idx < program.len() => (idx, Some(w)),
                    _ => (0, None),
                };
                let mut next_wait = None;
                self.running_reflex = reflex;
                let mut ended = false;
                let skip_spodalle_premature_shake = !reflex
                    && self.actors[a]
                        .model
                        .as_deref()
                        .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_SPODalle"))
                    && ai.behavior_ref(b).is_some_and(|br| !br.reflex && br.index == 1)
                    && {
                        let m = self.actors[a].mind.as_ref().unwrap();
                        let kind = m.vars.first().map_or(0, Value::int);
                        let force_fall = m.vars.get(15).is_some_and(Value::truthy);
                        let ray_u0 = self
                            .main_actor
                            .and_then(|r| self.actors[r].mind.as_ref())
                            .and_then(|rm| rm.vars.first())
                            .map_or(0, Value::int);
                        // Suppress premature shaking & 3-SPO Play/Stop sound spam on
                        // scripted-only slabs (`UByte_0 >= 3`, e.g. `GST_SPODalle_GrosseDalle_01`)
                        // and egg-triggered slabs (`UByte_0 == 2`, `YBA_Gen_fall_1..8`) when
                        // Rayman is not carrying an egg (`Rayman.UByte_0 != 5`).
                        !force_fall && (kind >= 3 || (kind == 2 && ray_u0 != 5))
                    };
                for (i, trees) in program.iter().enumerate().skip(start_idx) {
                    if skip_spodalle_premature_shake && i == 1 {
                        continue;
                    }
                    let resume = resume_wait.take();
                    match self.exec_list(ai, trees, Cx::of(a), resume.as_ref().map(|w| (w, 0)), 0) {
                        Flow::Suspend(w) => {
                            next_wait = Some((i, w));
                            break;
                        }
                        Flow::End => {
                            ended = true;
                            break;
                        }
                        Flow::Done | Flow::Break => {}
                    }
                    if self.actors[a].action_return & 1 != 0 {
                        break;
                    }
                }
                let actor = &mut self.actors[a];
                let action_ret = actor.action_return;
                let mind = actor.mind.as_mut().unwrap();
                // a script that switched behaviours leaves the old one's wait behind
                if mind.switches == switches {
                    *(if reflex { &mut mind.reflex_wait } else { &mut mind.rule_wait }) = next_wait;
                }
                let switched_self = ended && mind.changes[reflex as usize] != changes_before;
                if action_ret & 1 != 0 || !switched_self {
                    break;
                }
            }
        }
    }

    /// Runs the statements of a list (a script, a block, a macro).
    pub(crate) fn exec_list(&mut self, ai: &Ai, trees: &[Tree], cx: Cx, resume: Option<(&Wait, usize)>, depth: usize) -> Flow {
        let mut i = 0;
        let mut resume = resume;
        if let Some((w, d)) = resume {
            match w.path.get(d).and_then(|&idx| trees.iter().position(|t| t.index as u32 == idx)) {
                Some(p) => i = p,
                // the script changed under the wait: start over
                None => resume = None,
            }
        }
        while i < trees.len() {
            let t = &trees[i];
            let r = resume.take();
            let changes = self.changes_of(cx.scope);
            match (t.node.kind, t.node.name()) {
                (NodeKind::KeyWord, Some(k)) if k.starts_with("If") => {
                    let pass = self.if_holds(ai, k, t, cx);
                    let then = trees.get(i + 1).filter(|x| is_keyword(x, "Then"));
                    let other = if then.is_some() { trees.get(i + 2).filter(|x| is_keyword(x, "Else")) } else { None };
                    let used = 1 + then.is_some() as usize + other.is_some() as usize;
                    if let Some(block) = if pass { then } else { other } {
                        match self.exec_list(ai, &block.children, cx, None, depth) {
                            Flow::Done => {}
                            Flow::Break => return Flow::Break,
                            Flow::End => return Flow::End,
                            Flow::Suspend(mut w) => {
                                w.path.insert(0, block.index as u32);
                                return Flow::Suspend(w);
                            }
                        }
                    }
                    i += used;
                    continue;
                }
                (NodeKind::KeyWord, Some("Then")) | (NodeKind::KeyWord, Some("Else")) => {
                    // only reached by going on from a wait inside the block
                    if let Some((w, d)) = r {
                        match self.exec_list(ai, &t.children, cx, Some((w, d + 1)), depth) {
                            Flow::Done => {}
                            Flow::Break => return Flow::Break,
                            Flow::End => return Flow::End,
                            Flow::Suspend(mut w) => {
                                w.path.insert(0, t.index as u32);
                                return Flow::Suspend(w);
                            }
                        }
                        if is_keyword(t, "Then") && trees.get(i + 1).is_some_and(|x| is_keyword(x, "Else")) {
                            i += 1;
                        }
                    }
                }
                (NodeKind::Procedure, Some("Boucle")) => {
                    let count = t.children.first().map_or(0, |c| self.eval(ai, c, cx).int());
                    let mut nesting = 1;
                    let mut j = i + 1;
                    while j < trees.len() {
                        match (trees[j].node.kind, trees[j].node.name()) {
                            (NodeKind::Procedure, Some("Boucle")) => nesting += 1,
                            (NodeKind::Procedure, Some("FinBoucle")) => {
                                nesting -= 1;
                                if nesting == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    let body = &trees[(i + 1).min(trees.len())..j.min(trees.len())];
                    for _ in 0..count.clamp(0, 1000) {
                        match self.exec_list(ai, body, cx, None, depth) {
                            Flow::Done => {}
                            Flow::Break => break,
                            Flow::Suspend(w) => return Flow::Suspend(w),
                            Flow::End => return Flow::End,
                        }
                    }
                    i = j + 1;
                    continue;
                }
                (NodeKind::Procedure, Some("Break")) => return Flow::Break,
                // Exe 0x4ba69d: clears pending waits in the running intelligence
                // and aborts the behaviour for this tick.
                (NodeKind::Procedure, Some("BreakAI")) => {
                    if let Some(m) = self.actors[cx.scope].mind.as_mut() {
                        if self.running_reflex {
                            m.reflex_wait = None;
                        } else {
                            m.rule_wait = None;
                        }
                    }
                    return Flow::End;
                }
                (NodeKind::MetaAction, Some(name)) => {
                    let resumed = match r {
                        Some((w, d)) if d + 1 == w.path.len() => Some(w.kind.clone()),
                        _ => None,
                    };
                    let (done, kind) = match resumed {
                        Some(kind) => (self.wait_over(&kind, cx), kind),
                        None => self.start_meta(ai, name, t, cx),
                    };
                    if !done {
                        return Flow::Suspend(Wait { path: vec![t.index as u32], kind });
                    }
                }
                (NodeKind::Procedure, Some("CallSubRoutine")) => {
                    if let Some(p) = t.children.first().and_then(|c| self.eval(ai, c, cx).ptr()) {
                        let inside = match r {
                            Some((w, d)) if d + 1 < w.path.len() => Some((w, d + 1)),
                            _ => None,
                        };
                        let flow = if ai.macro_at(p).is_some() {
                            self.exec_macro(ai, p, cx, inside, depth + 1)
                        } else if let Some(program) = self.program(ai, p) {
                            let mut out = Flow::Done;
                            for trees in program.iter() {
                                match self.exec_list(ai, trees, cx, None, depth + 1) {
                                    Flow::Done | Flow::Break => {}
                                    Flow::End => {
                                        out = Flow::End;
                                        break;
                                    }
                                    Flow::Suspend(w) => {
                                        out = Flow::Suspend(w);
                                        break;
                                    }
                                }
                            }
                            out
                        } else {
                            Flow::Done
                        };
                        match flow {
                            Flow::Suspend(mut w) => {
                                w.path.insert(0, t.index as u32);
                                return Flow::Suspend(w);
                            }
                            Flow::End => return Flow::End,
                            Flow::Break | Flow::Done => {}
                        }
                    }
                }
                (NodeKind::SubRoutine, _) => {
                    if let Some(m) = t.node.ptr {
                        let inside = match r {
                            Some((w, d)) if d + 1 < w.path.len() => Some((w, d + 1)),
                            _ => None,
                        };
                        match self.exec_macro(ai, m, cx, inside, depth + 1) {
                            Flow::Suspend(mut w) => {
                                w.path.insert(0, t.index as u32);
                                return Flow::Suspend(w);
                            }
                            Flow::End => return Flow::End,
                            Flow::Break | Flow::Done => {}
                        }
                    }
                }
                _ => {
                    let armed_yield = self.actors[cx.scope].action_return & 1 != 0;
                    self.eval(ai, t, cx);
                    if self.changes_of(cx.scope) != changes || (armed_yield && self.actors[cx.scope].action_return & 1 != 0) {
                        return Flow::End;
                    }
                }
            }
            i += 1;
        }
        Flow::Done
    }

    fn exec_macro(&mut self, ai: &Ai, at: Ptr, cx: Cx, resume: Option<(&Wait, usize)>, depth: usize) -> Flow {
        if depth > MAX_MACRO_DEPTH {
            self.missing("Macro", "nested too deep");
            return Flow::Done;
        }
        let Some(trees) = self.macro_program(ai, at) else {
            self.missing("Macro", "that does not exist");
            return Flow::Done;
        };
        match self.exec_list(ai, &trees, cx, resume, depth) {
            Flow::Break => Flow::Done,
            other => other,
        }
    }

    /// How often a character has changed the kind of behaviour that runs
    /// (its rule or its reflex).
    fn changes_of(&self, a: ActorId) -> u32 {
        self.actors[a].mind.as_ref().map_or(0, |m| m.changes[self.running_reflex as usize])
    }

    fn wait_over(&self, kind: &WaitKind, cx: Cx) -> bool {
        match kind {
            WaitKind::Until(t) => self.clock.time_ms >= *t,
            WaitKind::ActionEnd => self.actors[cx.me].action_ended,
        }
    }

    /// Meta actions on arrival: whether they are over at once, and what they
    /// wait for otherwise.
    fn start_meta(&mut self, ai: &Ai, name: &'static str, t: &Tree, cx: Cx) -> (bool, WaitKind) {
        let args: Vec<Value> = t.children.iter().map(|c| self.eval(ai, c, cx)).collect();
        match name {
            "TIME_FrozenWait" => {
                let ms = args.first().map_or(0, |v| v.int());
                (ms <= 0, WaitKind::Until(self.clock.time_ms.saturating_add(ms.max(0) as u32)))
            }
            "ACTION_ExecuteAction" => {
                if let Some(Value::Ptr(p)) = args.first() {
                    self.change_action(cx.me, *p);
                }
                let has_frames = self.actors[cx.me]
                    .state
                    .and_then(|s| self.states.get(&s))
                    .is_some_and(|info| info.frames > 0.0);
                (!has_frames, WaitKind::ActionEnd)
            }
            "ACTION_WaitEndOfAction" | "ACTION_WaitEndOfAnim" => (false, WaitKind::ActionEnd),
            other => {
                // the camera moves of cutscenes
                self.missing("MetaAction", other);
                (true, WaitKind::ActionEnd)
            }
        }
    }

    /// The condition of an `If` keyword. `IfN` and `IfNotN` only look at it
    /// on every Nth turn of the mind thinking (when the low bits of its turn
    /// count are 0) and are false on the others, without evaluating it;
    /// `IfNotN` then holds when the condition doesn't (0x4f4fa0).
    fn if_holds(&mut self, ai: &Ai, keyword: &str, t: &Tree, cx: Cx) -> bool {
        let rest = keyword.trim_start_matches("If");
        let (negated, rest) = match rest.strip_prefix("Not") {
            Some(r) => (true, r),
            None => (false, rest),
        };
        match rest {
            "Debug" => return false,
            "U64" => return negated,
            _ => {}
        }
        let turn_ok = match rest.parse::<u32>() {
            Ok(n) if n > 0 => self.turn as u32 % n == 0,
            _ => true,
        };
        match t.children.first() {
            Some(c) if turn_ok => self.eval(ai, c, cx).truthy() != negated,
            _ => false,
        }
    }

    // ---- expressions

    pub(crate) fn eval(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Value {
        let n = &t.node;
        match n.kind {
            NodeKind::Constant | NodeKind::Mask | NodeKind::Caps | NodeKind::SoundEventRef | NodeKind::Module => Value::Int(n.as_i32()),
            NodeKind::Real => Value::Float(n.as_f32()),
            NodeKind::DsgVarRef | NodeKind::DsgVar | NodeKind::DsgVarId => self.var(cx.scope, n.param),
            NodeKind::KeyWord => self.keyword(n.name(), cx),
            NodeKind::Condition => self.condition(ai, t, cx),
            NodeKind::Operator => self.operator(ai, t, cx),
            NodeKind::Function => self.function(ai, t, cx),
            NodeKind::Procedure => self.procedure(ai, t, cx),
            NodeKind::Field => self.field(n.name(), cx.me),
            NodeKind::Vector => {
                let mut c = |i: usize| t.children.get(i).map_or(0.0, |c| self.eval(ai, c, cx).float());
                let (x, y, z) = (c(0), c(1), c(2));
                Value::Vector(glam::Vec3::new(x, y, z))
            }
            NodeKind::TextRef => self.texts.get(n.param as usize).map_or_else(|| Value::text(""), |s| Value::Text(s.clone())),
            NodeKind::String => n.ptr.and_then(|p| ai.strings.get(&p)).map_or_else(|| Value::text(""), |s| Value::text(s)),
            NodeKind::PersoRef
            | NodeKind::ActionRef
            | NodeKind::ComportRef
            | NodeKind::WayPointRef
            | NodeKind::GraphRef
            | NodeKind::Graph
            | NodeKind::SuperObjectRef
            | NodeKind::FamilyRef
            | NodeKind::ModelRef
            | NodeKind::ObjectTableRef
            | NodeKind::Light
            | NodeKind::VisualMaterial
            | NodeKind::GameMaterialRef
            | NodeKind::Button => Value::Ptr(n.ptr),
            NodeKind::SubRoutine => {
                // Macro reference value in an expression (e.g. `Comport_61 = macro@...`,
                // subsequently invoked by `CallSubRoutine(Comport_61)`). Statements are
                // executed directly in `exec_list`.
                Value::Ptr(n.ptr)
            }
            _ => {
                self.missing("Node", kind_name(n.kind));
                Value::Void
            }
        }
    }

    fn keyword(&mut self, name: Option<&'static str>, cx: Cx) -> Value {
        match name {
            Some("Me") => Value::Ptr(Some(self.actors[cx.scope].data)),
            Some("MainActor") => Value::Ptr(self.main_actor.map(|a| self.actors[a].data)),
            Some("EmptyText") => Value::text(""),
            Some("CapsNull") => Value::Int(0),
            Some("NoSoundEvent") => Value::Int(-1),
            // Nobody, Nowhere, NoInput, NoAction...: nothing of that kind
            Some(k) if k.starts_with("No") => Value::Ptr(None),
            other => {
                self.missing("KeyWord", other.unwrap_or("?"));
                Value::Void
            }
        }
    }

    pub(crate) fn var(&self, a: ActorId, index: u32) -> Value {
        self.actors[a].mind.as_ref().and_then(|m| m.vars.get(index as usize)).cloned().unwrap_or(Value::Void)
    }

    pub(crate) fn set_var(&mut self, ai: &Ai, a: ActorId, index: u32, value: Value) {
        let Some(mind) = self.actors[a].mind.as_mut() else { return };
        let ty = ai.model(mind.model).and_then(|m| m.dsg.entries.get(index as usize)).map(|e| e.ty);
        if let (Some(slot), Some(ty)) = (mind.vars.get_mut(index as usize), ty) {
            *slot = value.narrowed(ty);
        }
    }

    /// The character a value names.
    pub(crate) fn actor_of_value(&self, v: &Value) -> Option<ActorId> {
        v.ptr().and_then(|p| self.actor_of(p))
    }

    fn operator(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Value {
        let child = |this: &mut World, i: usize| t.children.get(i).map_or(Value::Void, |c| this.eval(ai, c, cx));
        let Some(name) = t.node.name() else {
            self.missing("Operator", "without a name");
            return Value::Void;
        };
        match name {
            "Operator_Plus" | "Operator_VectorPlusVector" => {
                let (a, b) = (child(self, 0), child(self, 1));
                arithmetic('+', &a, &b)
            }
            "Operator_Minus" | "Operator_VectorMinusVector" => {
                let (a, b) = (child(self, 0), child(self, 1));
                arithmetic('-', &a, &b)
            }
            "Operator_Mul" => {
                let (a, b) = (child(self, 0), child(self, 1));
                arithmetic('*', &a, &b)
            }
            "Operator_Div" => {
                let (a, b) = (child(self, 0), child(self, 1));
                arithmetic('/', &a, &b)
            }
            "Operator_Mod" => {
                let (a, b) = (child(self, 0), child(self, 1));
                arithmetic('%', &a, &b)
            }
            // either way round: Rayman's entry through a door computes its
            // speed as `0.001 * (Vector_23 - Vector_176)`
            "Operator_VectorMulScalar" => match (child(self, 0), child(self, 1)) {
                (Value::Vector(v), s) | (s, Value::Vector(v)) => Value::Vector(v * s.float()),
                (a, b) => Value::Vector(a.vector() * b.float()),
            },
            "Operator_VectorDivScalar" => {
                let (a, b) = (child(self, 0), child(self, 1));
                let d = b.float();
                Value::Vector(if d == 0.0 { glam::Vec3::ZERO } else { a.vector() / d })
            }
            "Operator_UnaryMinus" => match child(self, 0) {
                Value::Int(i) => Value::Int(i.wrapping_neg()),
                other => Value::Float(-other.float()),
            },
            "Operator_VectorUnaryMinus" => Value::Vector(-child(self, 0).vector()),
            ".X" => Value::Float(child(self, 0).vector().x),
            ".Y" => Value::Float(child(self, 0).vector().y),
            ".Z" => Value::Float(child(self, 0).vector().z),
            "Operator_Affect" => {
                let v = child(self, 1);
                if let Some(target) = t.children.first() {
                    self.assign(ai, target, v, cx);
                }
                Value::Void
            }
            "Operator_PlusAffect" | "Operator_MinusAffect" | "Operator_MulAffect" | "Operator_DivAffect" => {
                let op = match name {
                    "Operator_PlusAffect" => '+',
                    "Operator_MinusAffect" => '-',
                    "Operator_MulAffect" => '*',
                    _ => '/',
                };
                let (a, b) = (child(self, 0), child(self, 1));
                let v = arithmetic(op, &a, &b);
                if let Some(target) = t.children.first() {
                    self.assign(ai, target, v, cx);
                }
                Value::Void
            }
            "Operator_PlusPlusAffect" | "Operator_MinusMinusAffect" => {
                let a = child(self, 0);
                let v = arithmetic(if name == "Operator_PlusPlusAffect" { '+' } else { '-' }, &a, &Value::Int(1));
                if let Some(target) = t.children.first() {
                    self.assign(ai, target, v, cx);
                }
                Value::Void
            }
            ".X:=" | ".Y:=" | ".Z:=" => {
                let mut v = child(self, 0).vector();
                let x = child(self, 1).float();
                match name {
                    ".X:=" => v.x = x,
                    ".Y:=" => v.y = x,
                    _ => v.z = x,
                }
                if let Some(target) = t.children.first() {
                    self.assign(ai, target, Value::Vector(v), cx);
                }
                Value::Void
            }
            "Operator_Array" => {
                let (a, i) = (child(self, 0), child(self, 1).int());
                match a {
                    Value::Array(items) => usize::try_from(i).ok().and_then(|i| items.get(i)).cloned().unwrap_or(Value::Void),
                    _ => Value::Void,
                }
            }
            "Operator_AffectArray" => {
                let i = child(self, 1).int();
                let v = child(self, 2);
                if let Some(Value::Array(mut items)) = Some(child(self, 0)) {
                    if let Some(slot) = usize::try_from(i).ok().and_then(|i| items.get_mut(i)) {
                        *slot = v;
                        if let Some(target) = t.children.first() {
                            self.assign(ai, target, Value::Array(items), cx);
                        }
                    }
                }
                Value::Void
            }
            "Operator_Dot" => {
                let who = child(self, 0);
                match (self.actor_of_value(&who), t.children.get(1)) {
                    (Some(a), Some(right)) => self.eval(ai, right, Cx::of(a)),
                    _ => Value::Void,
                }
            }
            "Operator_Ultra" => {
                let who = child(self, 0);
                match (self.actor_of_value(&who), t.children.get(1)) {
                    (Some(a), Some(right)) => self.eval(ai, right, Cx { me: a, scope: cx.scope }),
                    _ => Value::Void,
                }
            }
            "Operator_ModelCast" => child(self, 1),
            other => {
                self.missing("Operator", other);
                Value::Void
            }
        }
    }

    /// Stores into what an assignment's left side names.
    pub(crate) fn assign(&mut self, ai: &Ai, target: &Tree, value: Value, cx: Cx) {
        match target.node.kind {
            NodeKind::DsgVarRef | NodeKind::DsgVar | NodeKind::DsgVarId => self.set_var(ai, cx.scope, target.node.param, value),
            NodeKind::Field => self.set_field(target.node.name(), cx.me, value),
            NodeKind::Operator => match (target.node.name(), target.children.as_slice()) {
                (Some("Operator_Dot"), [who, right]) => {
                    let who = self.eval(ai, who, cx);
                    if let Some(a) = self.actor_of_value(&who) {
                        self.assign(ai, right, value, Cx::of(a));
                    }
                }
                (Some("Operator_ModelCast"), [_, inner]) => self.assign(ai, inner, value, cx),
                (Some(component @ (".X" | ".Y" | ".Z")), [inner]) => {
                    // a part of a vector variable
                    let mut v = self.eval(ai, inner, cx).vector();
                    let x = value.float();
                    match component {
                        ".X" => v.x = x,
                        ".Y" => v.y = x,
                        _ => v.z = x,
                    }
                    self.assign(ai, inner, Value::Vector(v), cx);
                }
                (Some("Operator_Array"), [array, index]) => {
                    let i = self.eval(ai, index, cx).int();
                    if let Value::Array(mut items) = self.eval(ai, array, cx) {
                        if let Some(slot) = usize::try_from(i).ok().and_then(|i| items.get_mut(i)) {
                            *slot = value;
                            self.assign(ai, array, Value::Array(items), cx);
                        }
                    }
                }
                (Some(name), _) => self.missing("Assignment to operator", name),
                _ => {}
            },
            other => self.missing("Assignment to", kind_name(other)),
        }
    }
}

//! The player's keys, buttons and stick as the game's input actions.
//!
//! Every action the scripts ask about (`PressedBut(Action_Sauter)`,
//! `JustPressedBut(Action_Helico)`...) has a binding in the game data (see
//! [`r3_data::level::input`]): `Action_Sauter` is `Key_Sauter` or
//! `Pad_Sauter`, `Key_Sauter` is key C, and `Action_Helico` is
//! `Action_Sauter` again, so a press of the jump key in the air is also the
//! helicopter. Each tick every binding is worked out from what the player
//! holds, and from what the actions were the tick before for the "just"
//! ones.

use std::collections::{HashMap, HashSet};

use r3_data::level::fix::EntryAction;
use r3_data::level::input::{Binding, Edge};
use r3_data::level::memory::Ptr;

use crate::world::Input;

/// The game's input actions and their bindings.
#[derive(Debug, Clone, Default)]
pub struct Controls {
    actions: Vec<(Ptr, String, Option<Binding>)>,
    index: HashMap<Ptr, usize>,
}

/// How far a stick axis must go to validate an action bound to it.
const AXIS_DEAD_ZONE: f32 = 0.05;

impl Controls {
    pub fn new(actions: &[EntryAction]) -> Controls {
        let actions: Vec<_> = actions.iter().map(|e| (e.at, e.name.clone(), e.binding.clone())).collect();
        let index = actions.iter().enumerate().map(|(i, a)| (a.0, i)).collect();
        Controls { actions, index }
    }

    /// The address of an action by name.
    pub fn find(&self, name: &str) -> Option<Ptr> {
        self.actions.iter().find(|a| a.1 == name).map(|a| a.0)
    }

    /// A key that validates an action by the game's own bindings, if one
    /// does: the first key of its formula, through the actions it names.
    pub fn key_for(&self, name: &str) -> Option<u16> {
        fn first_key(c: &Controls, b: &Binding, depth: usize) -> Option<u16> {
            match b {
                Binding::Key(k, Edge::Pressed | Edge::JustPressed) => Some(*k),
                Binding::Or(x, y) | Binding::And(x, y) => first_key(c, x, depth).or_else(|| first_key(c, y, depth)),
                Binding::Action(at, Edge::Pressed | Edge::JustPressed) if depth < 8 => {
                    let i = *c.index.get(at)?;
                    first_key(c, c.actions[i].2.as_ref()?, depth + 1)
                }
                _ => None,
            }
        }
        let b = self.actions.iter().find(|a| a.1 == name)?.2.as_ref()?;
        first_key(self, b, 0)
    }

    /// The actions validated now, given what is held now and before, and
    /// the actions validated before.
    pub fn validated(&self, now: &Input, before: &Input, was: &HashSet<Ptr>) -> HashSet<Ptr> {
        let mut memo: Vec<Option<bool>> = vec![None; self.actions.len()];
        let mut busy = vec![false; self.actions.len()];
        let cx = Eval { controls: self, now, before, was };
        (0..self.actions.len()).filter(|&i| cx.action(i, &mut memo, &mut busy)).map(|i| self.actions[i].0).collect()
    }
}

struct Eval<'a> {
    controls: &'a Controls,
    now: &'a Input,
    before: &'a Input,
    was: &'a HashSet<Ptr>,
}

impl Eval<'_> {
    fn action(&self, i: usize, memo: &mut Vec<Option<bool>>, busy: &mut Vec<bool>) -> bool {
        if let Some(v) = memo[i] {
            return v;
        }
        // an action that names itself, through others, is not validated by that
        if busy[i] {
            return false;
        }
        busy[i] = true;
        let v = self.controls.actions[i].2.as_ref().is_some_and(|b| self.holds(b, memo, busy));
        busy[i] = false;
        memo[i] = Some(v);
        v
    }

    fn holds(&self, b: &Binding, memo: &mut Vec<Option<bool>>, busy: &mut Vec<bool>) -> bool {
        match b {
            Binding::And(x, y) => self.holds(x, memo, busy) && self.holds(y, memo, busy),
            Binding::Or(x, y) => self.holds(x, memo, busy) || self.holds(y, memo, busy),
            Binding::Not(x) => !self.holds(x, memo, busy),
            Binding::Key(k, edge) => edge.holds(self.now.keys.contains(k), self.before.keys.contains(k)),
            Binding::Mouse(m, edge) => edge.holds(self.now.mouse_buttons.contains(m), self.before.mouse_buttons.contains(m)),
            Binding::Pad { pad: 0, button, edge } => edge.holds(self.now.pad_buttons.contains(button), self.before.pad_buttons.contains(button)),
            Binding::Pad { .. } => false,
            Binding::Axis { pad: 0, axis, .. } => {
                let value = match axis {
                    4 => self.now.stick[0],
                    5 => self.now.stick[1],
                    _ => 0.0,
                };
                value.abs() > AXIS_DEAD_ZONE
            }
            Binding::Axis { .. } => false,
            Binding::Action(at, edge) => {
                let Some(&i) = self.controls.index.get(at) else { return false };
                let now = self.action(i, memo, busy);
                edge.holds(now, self.was.contains(at))
            }
            Binding::Other(_) => false,
        }
    }
}
